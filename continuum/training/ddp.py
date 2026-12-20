"""
Two-GPU training for Kaggle "GPU T4 x2" — DistributedDataParallel (DDP).

Why this module exists
----------------------
A single process cannot use both T4s for this model. DataParallel only splits
the batch for the module's __call__, and this trainer calls a method
(forward_parallel), so the second GPU stayed idle. DDP is the supported way:
one process per GPU, gradients averaged with NCCL all-reduce.

How it works (verified with 2 CPU processes and the gloo backend)
----------------------------------------------------------------
1. `launch(cfg)` prepares the tokenized dataset cache once (parent process).
2. `torch.multiprocessing.spawn` starts one child per GPU. spawn is required:
   the notebook has already touched CUDA, and forking a CUDA context corrupts
   every child.
3. Each child builds its own model on its own GPU, wraps it in
   DistributedDataParallel, and trains on its own shard of the data.
4. The model gets `_train_parallel = True`, so the DDP `__call__` runs the
   parallel training forward (see ContinuumModel.forward).
5. Gradients are all-reduced only on the last micro-batch of each gradient
   accumulation group (no_sync), so the network is not paid for 4 times.
6. Only rank 0 writes checkpoints, and validation is all-reduced so all ranks
   agree on which epoch is best.

Usage (notebook):
    from continuum.training.ddp import launch
    launch({"tokenizer": TOK_TOKENIZER, "dataset_cache": DATASET_CACHE,
            "checkpoint_dir": CHECKPOINT_DIR, "epochs": 3,
            "batch_size": 24, "grad_accum": 4,
            "seq_len_start": 64, "seq_len_end": 128})

Usage (shell):
    python -m continuum.training.ddp --world 2 --tokenizer t.json \
        --dataset-cache ds.pt --checkpoint-dir checkpoints --epochs 3
"""

import datetime
import json
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset

from continuum.conversation.dataset import ConversationalDataset
from continuum.model.model import (
    create_continuum_nano,
    create_continuum_small,
    create_continuum_medium,
    create_continuum_max,
)
from continuum.tokenizer.bpe import ContinuumTokenizer
from continuum.training.trainer import ContinuumTrainer

TIERS = {
    "nano": create_continuum_nano,
    "small": create_continuum_small,
    "medium": create_continuum_medium,
    "max": create_continuum_max,
}

DEFAULTS = {
    "tier": "max",
    "vocab_size": 3840,
    "epochs": 8,
    "batch_size": 16,
    "grad_accum": 4,
    # ⚡ QUALITY: the old 64→128 curriculum cut most answers. Dolly+Alpaca
    # answers are ~98 supervised tokens at the median and ~289 at p90, so a
    # 128-token window trained the model on half-finished replies (it never
    # saw an answer end). 384 keeps 96% of answers whole.
    "seq_len_start": 128,
    "seq_len_end": 384,
    "warmup_steps": 200,
    "learning_rate": 3e-4,
    "weight_decay": 0.1,
    "max_grad_norm": 1.0,
    "num_workers": 0,
    "prefetch_factor": 4,  # batches queued per loader worker (GPU never starves); 0 workers disables multiprocessing
    "log_interval": 50,
    "max_seq_len": 512,  # same as the notebook v4 cache (seq_len_end=384)
    "backend": None,  # nccl on GPU, gloo on CPU
    "ddp_timeout_min": 30,  # process-group timeout; 10 min (torch default) is tight on T4
    # ⚡ FIX: DDP training forward must stay eager. On Kaggle T4, the
    # torch.compile forward left an AOTAutograd graph whose backward failed
    # (InductorError, then "Trying to backward through the graph a second
    # time"). Eager DDP trains reliably; math is unchanged.
    "compile_model": False,
    # ⚡ QUALITY: average the last 2 epochs' weights (SWA) and keep them when
    # they beat the best single epoch. No extra training compute.
    "use_swa": True,
    "swa_last_epochs": 2,
    # ⚡ ADL: run a full adaptive-depth step every Nth optimizer step so the
    # halting head also trains. 0 = legacy fast path only.
    "adl_train_every": 4,
}


class _CompiledWithFallback:
    """Call a compiled training forward; drop to eager for good on any error."""

    def __init__(self, eager_fn, compiled_fn):
        self._eager = eager_fn
        self._compiled = compiled_fn
        self._broken = False

    def __call__(self, *args, **kwargs):
        if not self._broken:
            try:
                return self._compiled(*args, **kwargs)
            except Exception as e:
                self._broken = True
                print(f"  ⚠️ compiled training forward failed ({type(e).__name__}: {e}) "
                      "— using eager for the rest of the run", flush=True)
        return self._eager(*args, **kwargs)


def _enable_compiled_forward(model, device, backend):
    """Attach a compiled forward_parallel to the model (DDP-safe, with fallback).

    PyTorch recommends compiling the inner module and then wrapping it in DDP,
    not compiling the DDP wrapper. The function is verified once on a tiny
    tensor before training; if compilation fails here or later, training runs
    eager.
    """
    if backend != "nccl" or not torch.cuda.is_available():
        return False
    try:
        from torch._dynamo import config as _dynamo_config
        _dynamo_config.cache_size_limit = 64  # curriculum + bucketed shapes
        _dynamo_config.capture_scalar_outputs = True
        compiled = torch.compile(model.forward_parallel, mode="default", fullgraph=False)
        ids = torch.zeros(2, 32, dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = compiled(ids, core_max_loops=1)
        _ = out["logits"].shape
        model._compiled_train_fwd = _CompiledWithFallback(model.forward_parallel, compiled)
        print(f"  ✅ torch.compile active on training forward (rank {torch.distributed.get_rank()})",
              flush=True)
        return True
    except Exception as e:
        model._compiled_train_fwd = None
        print(f"  ⚠️ torch.compile unavailable ({type(e).__name__}: {e}) — using eager",
              flush=True)
        return False


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class TokenDataset(Dataset):
    """Pre-built (input_ids, labels) tensors."""

    def __init__(self, samples, indices):
        self.items = [
            (torch.tensor(samples[i][0], dtype=torch.long),
             torch.tensor(samples[i][1], dtype=torch.long))
            for i in indices
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    input_ids = pad_sequence([b[0] for b in batch], batch_first=True, padding_value=0)
    labels = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=-100)
    return {"input_ids": input_ids, "labels": labels}


class RankBucketBatchSampler(torch.utils.data.Sampler):
    """Length-bucketed batches for ONE rank, same batch count on every rank.

    DDP hangs when ranks step different numbers of times, so the last batch of
    a rank is padded with repeated samples instead of being dropped.
    """

    def __init__(self, lengths, indices, batch_size, shuffle=True, seed=1234):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.indices = list(indices)
        self.lengths = [lengths[i] for i in self.indices]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        import random
        rng = random.Random(self.seed + self.epoch)
        pairs = sorted(zip(self.indices, self.lengths), key=lambda p: p[1])
        order = [p[0] for p in pairs]
        if self.shuffle:
            # Shuffle inside length-similar groups, then shuffle the groups.
            span = self.batch_size * 10
            groups = [order[i:i + span] for i in range(0, len(order), span)]
            rng.shuffle(groups)
            order = []
            for g in groups:
                rng.shuffle(g)
                order.extend(g)
        for i in range(0, len(order), self.batch_size):
            batch = order[i:i + self.batch_size]
            if len(batch) < self.batch_size:
                batch = batch + order[:self.batch_size - len(batch)]
            yield batch


def _split_indices(n_samples, world_size, rank, val_fraction=0.1, seed=1234, groups=None):
    """Shuffled train/val split, then this rank's equal-sized shard.

    ⚡ QUALITY: when `groups` is given (one id per sample, shared by all chunks
    of the same conversation), whole conversations go to train OR val. Before,
    long conversations were split into overlapping chunks that could land on
    both sides, so validation saw text the model trained on and the "best"
    epoch could be chosen on leaked data.
    """
    import random
    rng = random.Random(seed)
    idx = list(range(n_samples))
    if groups is None or len(groups) != n_samples:
        rng.shuffle(idx)
        val_n = max(world_size, int(n_samples * val_fraction))
        val_n -= val_n % world_size
        val_idx = idx[:val_n]
        train_idx = idx[val_n:]
        train_idx = train_idx[:(len(train_idx) // world_size) * world_size]
        return train_idx[rank::world_size], val_idx[rank::world_size]

    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    gids = list(by_group.keys())
    rng.shuffle(gids)
    target_val = int(n_samples * val_fraction)
    val_idx, train_idx = [], []
    for g in gids:
        if len(val_idx) < target_val:
            val_idx.extend(by_group[g])
        else:
            train_idx.extend(by_group[g])
    # Equal shard sizes: ranks must run the same number of batches.
    train_idx = train_idx[:(len(train_idx) // world_size) * world_size]
    val_idx = val_idx[:(len(val_idx) // world_size) * world_size]
    return train_idx[rank::world_size], val_idx[rank::world_size]


# ---------------------------------------------------------------------------
# Dataset preparation (parent process, once)
# ---------------------------------------------------------------------------

def ensure_dataset(cfg):
    """Build the tokenized dataset cache if it is missing. Returns its path."""
    cache = cfg.get("dataset_cache")
    if cache and os.path.exists(cache):
        return cache
    tokenizer = ContinuumTokenizer.load(cfg["tokenizer"])
    ds = ConversationalDataset(tokenizer, max_seq_len=cfg.get("max_seq_len", 512))
    if cfg.get("jsonl"):
        ds.load_from_jsonl(cfg["jsonl"], max_samples=cfg.get("max_samples"))
        if not ds.samples:
            raise SystemExit(f"No usable conversations in {cfg['jsonl']}")
    else:
        # No cache and no jsonl: build the enhanced v4 mix directly.
        ds.load_v4_mix(
            target_total=cfg.get("target_total", 300000),
            cache_path=None, include_hub=True,
        )
        if not ds.samples:
            raise SystemExit("v4 data mix produced no usable conversations")
    if cache:
        ds.save(cache)
    return cache


# ---------------------------------------------------------------------------
# One process per GPU
# ---------------------------------------------------------------------------

def _train_rank(rank, world_size, cfg, device, backend):
    tokenizer = ContinuumTokenizer.load(cfg["tokenizer"])
    ds = ConversationalDataset.load(cfg["dataset_cache"], tokenizer)
    lengths = [len(s[0]) for s in ds.samples]

    train_idx, val_idx = _split_indices(len(ds.samples), world_size, rank,
                                        groups=getattr(ds, "groups", None))
    train_ds = TokenDataset(ds.samples, train_idx)
    val_ds = TokenDataset(ds.samples, val_idx)

    # Sampler positions are LOCAL to this rank's dataset (0..n-1); lengths are
    # looked up in the same local order so bucketing still groups equal sizes.
    train_sampler = RankBucketBatchSampler(
        [lengths[i] for i in train_idx], range(len(train_idx)), cfg["batch_size"]
    )
    # ⚡ FIX (misleading val number): shuffle=False made the val loader walk the
    # length-sorted order, so validate()'s first 20 batches were the 20 SHORTEST
    # samples of the split. That metric (val_loss 1.71) did not describe the
    # model at all: the same weights score ~6.5 on ordinary samples. Shuffle so
    # the measured batches are a random, representative sample.
    val_sampler = RankBucketBatchSampler(
        [lengths[i] for i in val_idx], range(len(val_idx)), cfg["batch_size"],
        shuffle=True,
    )
    common = dict(num_workers=cfg["num_workers"], collate_fn=_collate,
                  pin_memory=(backend == "nccl"),
                  persistent_workers=cfg["num_workers"] > 0,
                  # ⚡ SPEED: keep 4 batches queued per worker so the GPU never
                  # waits on the next batch. Bucketed batches are already
                  # tokenized, so this only costs host RAM, never quality.
                  prefetch_factor=cfg.get("prefetch_factor", 4) if cfg["num_workers"] > 0 else None)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **common)
    # Validation runs in the main process. Spawning worker processes here makes
    # torch share the whole token tensor through /dev/shm, and on Kaggle that
    # raised "unable to mmap ... Cannot allocate memory" at the end of epoch 1.
    # Val batches are cheap (one pass, no backward), so no workers are needed.
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=0,
                            collate_fn=_collate, pin_memory=(backend == "nccl"))

    if rank == 0:
        print(f"  DDP: {world_size} processes, {len(train_idx)} train / "
              f"{len(val_idx)} val samples per rank, "
              f"{len(train_loader)} batches/epoch/rank")

    model = TIERS[cfg["tier"]](vocab_size=cfg["vocab_size"])
    model.to(device)
    # Training forward through DDP's __call__ (see ContinuumModel.forward).
    model._train_parallel = True
    # ⚡ SPEED: compile the INNER module's training forward before DDP wraps
    # it (PyTorch's recommended order). Any compile failure falls back to eager.
    if cfg.get("compile_model", False):
        _enable_compiled_forward(model, device, backend)
    # The halting head is unused on the fast training path, so DDP must be told
    # that some parameters get no gradient.
    ddp_model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[rank] if backend == "nccl" else None,
        output_device=rank if backend == "nccl" else None,
        # ⚡ SPEED: the fast forward path multiplies the halting head and PMB
        # write parameters by 0.0 (ContinuumModel._fast_path_zero_anchor), so
        # every parameter gets a gradient (possibly zero) and DDP no longer
        # needs a graph walk for unused parameters on every step. Same grads.
        find_unused_parameters=False,
        # ⚡ SPEED: all-reduce straight out of the gradient buckets (no extra
        # copy per parameter) and skip the per-forward buffer broadcast — every
        # rank starts from the same weights and no buffer changes in forward.
        # Same gradients, same math, less DDP overhead per step.
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )

    trainer = ContinuumTrainer(
        model=ddp_model,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        warmup_steps=cfg["warmup_steps"],
        checkpoint_dir=cfg["checkpoint_dir"],
        log_interval=cfg["log_interval"],
        device="cuda" if backend == "nccl" else "cpu",
        use_amp=True,
        compile_model=False,
        use_parallel_forward=True,
        adl_train_every=cfg.get("adl_train_every", 0),
        use_swa=cfg.get("use_swa", False),
        swa_last_epochs=cfg.get("swa_last_epochs", 2),
    )

    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=cfg["epochs"],
        seq_len_start=cfg["seq_len_start"],
        seq_len_end=cfg["seq_len_end"],
        grad_accum_steps=cfg["grad_accum"],
    )

    # is_best=False: best_model.pt already holds the best-validation epoch.
    # Passing True here overwrote it with the LAST epoch, which can be worse
    # than the best (the cosine tail often ends slightly above the best val).
    trainer.save_checkpoint(cfg["epochs"], is_best=False)
    if rank == 0:
        # ⚡ FIX: export the BEST-validation weights, not the last epoch. SWA
        # (when accepted) is already stored in best_model.pt, so loading that
        # file exports best-epoch or SWA weights, whichever validated lower.
        _best_path = os.path.join(cfg["checkpoint_dir"], "best_model.pt")
        if os.path.exists(_best_path):
            try:
                _best = torch.load(_best_path, map_location="cpu", weights_only=False)
                trainer.raw_model.load_state_dict(_best["model_state_dict"])
                print(f"  ✅ Exporting best-validation weights (val_loss={trainer.best_val_loss:.4f})")
            except Exception as _best_err:
                print(f"  ⚠️ best_model.pt not loaded ({_best_err}) — exporting current weights")
        # Same file the single-GPU notebook and the phone loader expect.
        export = os.path.join(cfg["checkpoint_dir"], "continuum_max_for_mobile.pt")
        torch.save({
            "model_state_dict": trainer.raw_model.state_dict(),
            "config": trainer.raw_model.config,
            "global_step": trainer.global_step,
        }, export)
        size_mb = os.path.getsize(export) / (1024 * 1024)
        print(f"  ✅ Exported {export} ({size_mb:.0f} MB FP32)")

        # ⚡ KEEP THE RUN RECORD: the notebook needs these metrics after the
        # DDP processes exit (CELL 8b writes training_summary.json from them),
        # and a copy of the tokenizer makes the output usable on its own even
        # if the session is killed later.
        try:
            with open(os.path.join(cfg["checkpoint_dir"], "ddp_history.json"), "w") as f:
                json.dump({
                    "timestamp": datetime.datetime.now().isoformat(),
                    "model_params": int(trainer.raw_model.num_params),
                    "train_losses": history.get("train_losses", []),
                    "val_losses": history.get("val_losses", []),
                    "val_ppls": history.get("val_ppls", []),
                    "epochs": history.get("epochs", []),
                    "global_step": int(trainer.global_step),
                    "best_val_loss": float(trainer.best_val_loss),
                }, f, indent=2)
            import shutil
            shutil.copy(cfg["tokenizer"],
                        os.path.join(cfg["checkpoint_dir"], "tokenizer_4k.json"))
            print("  ✅ Saved ddp_history.json and tokenizer_4k.json")
        except Exception as _hist_err:
            print(f"  ⚠️ History/tokenizer save skipped ({_hist_err})")

        # ⚡ PROOF: print real replies from the weights we just saved. Before
        # this, a run could end with a good-looking val_loss and a model that
        # answered with garbage, and the log gave no way to see it.
        try:
            from continuum.conversation.template import Conversation
            chatbot = ContinuumTokenizer.load(cfg["tokenizer"])
            gen_model = trainer.raw_model
            gen_model.eval()
            conv = Conversation()
            for question in ("What is artificial intelligence?",
                             "Name three colours."):
                conv.add_user_message(question)
                prompt = conv.get_prompt(add_generation_prompt=True)
                ids = torch.tensor([chatbot.encode_with_special(
                    prompt, add_bos=True, add_eos=False)[-512:]])
                out_ids, _ = gen_model.generate(
                    ids.to(next(gen_model.parameters()).device),
                    max_new_tokens=48, temperature=0.7, top_k=40, top_p=0.9,
                )
                reply = chatbot.decode(out_ids[0, ids.shape[1]:].tolist())
                print(f"  🗣️ Q: {question}\n     A: {reply}")
        except Exception as _gen_err:
            print(f"  ⚠️ Reply sample skipped ({type(_gen_err).__name__}: {_gen_err})")


def ddp_worker(rank, world_size, cfg, master_port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    backend = cfg.get("backend") or ("nccl" if torch.cuda.is_available() else "gloo")
    if backend == "nccl":
        # ⚡ FIX: Kaggle's T4 pair sits behind a virtualized PCIe fabric where
        # NCCL peer-to-peer is unstable. The first all-reduce then hangs until
        # the 10-minute watchdog kills the run (seen on 2026-12-10). Disabling
        # P2P/IB makes NCCL use shared memory/TCP, which is stable there.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    try:
        # ⚡ FIX: the CUDA device MUST be selected (and passed as device_id) BEFORE
        # init_process_group. Otherwise rank 1 builds its NCCL communicator on
        # GPU 0 while its tensors live on GPU 1, and the first all-reduce hangs
        # (pytorch/pytorch#142356).
        if backend == "nccl":
            torch.cuda.set_device(rank)
            device = f"cuda:{rank}"
            timeout = datetime.timedelta(minutes=cfg.get("ddp_timeout_min", 30))
            try:
                dist.init_process_group(
                    backend=backend, rank=rank, world_size=world_size,
                    device_id=torch.device(device), timeout=timeout,
                )
            except TypeError:
                dist.init_process_group(backend=backend, rank=rank,
                                        world_size=world_size, timeout=timeout)
        else:
            device = "cpu"
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        print(f"  [rank {rank}] {backend} ready on {device}", flush=True)
        _train_rank(rank, world_size, cfg, device, backend)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(cfg, world_size=None):
    """Start one training process per GPU. Blocks until training is done."""
    full = dict(DEFAULTS)
    full.update(cfg)
    if world_size is None:
        world_size = min(2, torch.cuda.device_count() or 1)
    if full.get("dataset_cache"):
        ensure_dataset(full)
    # The notebook has already built and warmed a single-GPU model. Release the
    # parent's cached GPU blocks so rank 0 starts with the full device memory.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # already set by the kernel; spawn is what we want
    print(f"Launching DDP: world_size={world_size} "
          f"(backend={'nccl' if torch.cuda.is_available() else 'gloo'})")
    mp.spawn(ddp_worker, args=(world_size, full, _free_port()),
             nprocs=world_size, join=True)


def main():
    import argparse
    p = argparse.ArgumentParser(description="Two-GPU DDP training")
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--tier", default="max", choices=list(TIERS))
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--dataset-cache", required=True)
    p.add_argument("--jsonl", help="Build the cache from this JSONL if missing")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    # CLI defaults must match DEFAULTS above; otherwise argparse silently
    # overrides the tuned recipe (e.g. old 64→128 cut most answers in half).
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    p.add_argument("--seq-len-start", type=int, default=DEFAULTS["seq_len_start"])
    p.add_argument("--seq-len-end", type=int, default=DEFAULTS["seq_len_end"])
    p.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    a = p.parse_args()
    launch({
        "tier": a.tier, "tokenizer": a.tokenizer,
        "dataset_cache": a.dataset_cache, "jsonl": a.jsonl,
        "checkpoint_dir": a.checkpoint_dir, "epochs": a.epochs,
        "batch_size": a.batch_size, "grad_accum": a.grad_accum,
        "seq_len_start": a.seq_len_start, "seq_len_end": a.seq_len_end,
        "num_workers": a.num_workers,
    }, world_size=a.world)


if __name__ == "__main__":
    main()
