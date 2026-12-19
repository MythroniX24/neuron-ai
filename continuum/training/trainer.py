"""
Training Loop for Continuum SLM (Section 18).

Implements:
- Parallel scan training (via GLT parallel formulation)
- Sequence-length curriculum
- Gradient clipping and stability monitoring
- Staged complexity introduction
- Checkpointing
- AMP mixed precision, fused AdamW, torch.compile support
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional
from tqdm import tqdm

from continuum.model.model import ContinuumModel
from continuum.training.losses import ContinuumLoss, SparsityMonitor


class ContinuumTrainer:
    """
    Trainer for Continuum SLM with all architecture-specific features.

    Features:
    - AMP (Automatic Mixed Precision) for 2x faster training on T4
    - Fused AdamW optimizer for 10-20% faster optimizer step
    - torch.compile support for kernel fusion
    - Gradient accumulation
    - Sequence-length curriculum

    Usage:
        model = create_continuum_nano()
        trainer = ContinuumTrainer(model, ...)
        trainer.train(train_dataloader, val_dataloader, num_epochs=10)
    """

    def __init__(
        self,
        model: ContinuumModel,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        max_grad_norm: float = 1.0,
        warmup_steps: int = 1000,
        checkpoint_dir: str = "checkpoints",
        log_interval: int = 100,
        device: str = "cpu",
        use_amp: bool = True,
        compile_model: bool = False,
        compile_mode: str = "auto",  # "auto"/"default" = no CUDA graphs (T4-safe); "max-autotune" = graphs
        use_multi_gpu: bool = True,
        use_parallel_forward: bool = True,
        use_gradient_checkpointing: bool = False,  # ⚡ Phase 8: Save VRAM on embedding output
        adl_train_every: int = 0,  # ⚡ 0 = never (legacy); N = every Nth optimizer step runs full-ADL
        use_swa: bool = False,  # ⚡ average the last epochs' weights (SWA), zero training cost
        swa_last_epochs: int = 2,  # how many final epochs go into the SWA average
        seq_len_align: int = 32,  # ⚡ pad batch length to this grid for compile shape stability
    ):
        self.model = model
        self.device = device

        # ⚡ DDP support: when the launcher hands us a DistributedDataParallel
        # module, keep a plain reference to the inner model for state_dict,
        # config and attribute access, and remember rank/world size so only
        # rank 0 writes checkpoints and every rank agrees on validation.
        self.is_ddp = False
        self.rank = 0
        self.world_size = 1
        _base_model = model
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            self.is_ddp = True
            _base_model = model.module
            try:
                import torch.distributed as _dist
                if _dist.is_initialized():
                    self.rank = _dist.get_rank()
                    self.world_size = _dist.get_world_size()
            except Exception:
                pass
        self.checkpoint_dir = checkpoint_dir
        self.log_interval = log_interval
        self.use_amp = use_amp and (device == "cuda")
        # ⚡ AMP dtype: fp16 on Turing (T4/P100 — fast half-precision cores) and
        # bf16 on Ampere+ (A100/L4/4090). bf16 has the same exponent range as
        # fp32, so it needs NO GradScaler and never skips a step on overflow.
        self.amp_dtype = torch.float16
        if self.use_amp:
            try:
                if torch.cuda.get_device_capability(0)[0] >= 8:
                    self.amp_dtype = torch.bfloat16
            except Exception:
                pass
        # ⚡ ADL training cadence: 0 keeps the legacy pure-1-loop fast path (the
        # halting head then learns only via the fast-path ponder prior). A
        # positive N schedules every Nth optimizer step as a full-ADL step
        # (core_max_loops=None) so the halting head also receives the CE
        # counter-pressure that justifies looping when it genuinely helps.
        self.adl_train_every = max(0, adl_train_every)

        self.model.to(device)
        if device == "cuda":
            # ⚡ Use the fastest safe matmul precision available on this GPU.
            # On Ampere+ this enables TF32; on Turing (T4) it is a no-op, so
            # it cannot hurt the target hardware.
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
            # ⚡ cudnn autotuner: benchmarks kernels once per input shape, then reuses.
            # Bucket sampler yields ~a dozen distinct shapes — tiny one-off cost,
            # faster kernels for the entire run.
            torch.backends.cudnn.benchmark = True
        self.use_parallel_forward = use_parallel_forward
        # ⚡ QUALITY: SWA (Stochastic Weight Averaging). Averaging the weights
        # of the last few epochs lands in a flatter minimum and usually lowers
        # validation loss at ZERO training cost (only a weight copy per epoch
        # and one extra validation pass at the end). Selected only when it
        # beats the best single-epoch validation loss.
        self.use_swa = bool(use_swa)
        self.swa_last_epochs = max(1, int(swa_last_epochs))
        # ⚡ SPEED: bucket batches have hundreds of slightly different lengths;
        # torch.compile then recompiles until its cache limit and falls back to
        # eager. Rounding batch length up to a 32-token grid gives ~12 shapes
        # per curriculum stage. Padding is masked in the loss and PMB readout,
        # so real-token values stay the same.
        self.seq_len_align = max(1, int(seq_len_align))
        self._swa_state = None
        self._swa_count = 0
        # ⚡ FIX: store the flag — the notebook checks
        # trainer.use_gradient_checkpointing at train time, but the
        # attribute was never assigned (AttributeError crash).
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # ⚡ Phase 8: Gradient checkpointing for FactorizedEmbedding
        # The embedding output is [B, L, d_model] which is large.
        # Checkpointing tells autograd to NOT store intermediate activations —
        # they're recomputed during backward. Saves ~15% VRAM at ~5% compute cost.
        if use_gradient_checkpointing and device == "cuda":
            from torch.utils.checkpoint import checkpoint as _cp_checkpoint
            _orig_embed = _base_model.embedding.embed
            _base_model.embedding.embed = lambda token_ids: _cp_checkpoint(
                _orig_embed, token_ids, use_reentrant=False
            )
            print("  ✅ Gradient checkpointing enabled for FactorizedEmbedding (-15% VRAM)")

        # Flag for notebook display
        self.use_compiled = False
        self.compile_mode = None

        # ⚡ FIX (compile was dead code): training calls
        # raw_model.forward_parallel(), NOT the module's __call__. Compiling the
        # MODULE therefore fused nothing — attribute access reaches the greedy
        # method on the original module. Compile the training function itself.
        self._fwd_train = None
        self._fwd_val = None
        if self.is_ddp:
            if getattr(_base_model, "_compiled_train_fwd", None) is not None:
                print("  ✅ DDP: torch.compile active on the per-rank training forward")
            else:
                print("  ℹ️  DDP: torch.compile skipped (use the per-rank plain path)")
        elif compile_model and device == "cuda":
            mode = "max-autotune" if compile_mode == "max-autotune" else "default"
            try:
                from torch._dynamo import config as _dynamo_config
                _dynamo_config.capture_scalar_outputs = True
                # Same limit DDP sets: enough for every aligned length x
                # fast/full-ADL graph without surprise eager fallback.
                _dynamo_config.cache_size_limit = 64
                if mode == "max-autotune":
                    # CUDA graphs OOM at T4 batch sizes; only when asked for.
                    from torch._inductor import config as _inductor_config
                    _inductor_config.triton.cudagraphs = True
                    _inductor_config.max_autotune = True
                    _inductor_config.coordinate_descent_tuning = True
                    print("  ⏳ max-autotune autotunes kernels at first call (~5 min)...")
                fwd = torch.compile(
                    self.raw_model.forward_parallel, mode=mode, fullgraph=False
                )
                self._fwd_train = fwd
                self._fwd_val = fwd
                self.compile_mode = mode
                # torch.compile is lazy — it only fails when first CALLED. Run
                # one tiny step now so a compiler problem falls back to eager
                # here, instead of crashing in the middle of an epoch.
                self._verify_compiled()
            except Exception as e:
                print(f"  ⚠️ torch.compile unavailable: {e} — using eager")
                self._fwd_train = self._fwd_val = None
                self.use_compiled = False

        # ⚡ FIX (fake multi-GPU removed): the old code wrapped the model in
        # DataParallel and reported "using 2 GPUs", but DataParallel only
        # splits the batch for the module's __call__ — and every training step
        # calls raw_model.forward_parallel() directly. The wrap was inert AND
        # harmful: save_checkpoint() then saw the DataParallel wrapper, so
        # state_dict keys gained a "module." prefix and the exported phone
        # model could not be loaded. Training runs on ONE GPU; a real 2-GPU
        # path needs DistributedDataParallel in a separate process.
        self.n_gpus = self.world_size
        # Raw module reference — every attribute call goes through this.
        self.raw_model = _base_model
        # ⚡ FIX (wrong message): this line also printed inside a DDP run, so the
        # log said "training uses GPU 0 only" while rank 1 was already training
        # on cuda:1. Report the truth for the process type we are in.
        if self.is_ddp:
            # gloo runs on CPU (backend != nccl); get_device_name would crash there.
            _dev_name = (torch.cuda.get_device_name(device)
                         if torch.cuda.is_available() and str(device).startswith("cuda")
                         else "cpu")
            print(f"  ✅ DDP: {self.world_size} GPU processes; this rank is "
                  f"{self.rank} on {device} ({_dev_name})")
        elif use_multi_gpu and device == "cuda" and torch.cuda.device_count() > 1:
            print(f"  ℹ️  Single-process trainer: {torch.cuda.device_count()} GPUs "
                  f"visible, this process uses {device} only. Training on both "
                  "GPUs runs through the DDP launcher (one process per GPU), "
                  "not through this object.")

        # ⚡ Phase 15: Param Groups — no weight decay on biases, norms, and embeddings.
        # This is standard practice in GPT-3, Llama, etc.:
        # - Biases: should NOT be decayed (they shift the activation distribution)
        # - Norm scales (RMSNorm.scale): should NOT be decayed (they normalize)
        # - Embedding table: should NOT be decayed (tied weights, decay hurts vocab)
        # - Static anchors: should NOT be decayed (learned registers, not weights)
        # Quality improvement AND slightly faster (optimizer skips decay on those params).
        no_decay_patterns = ["bias", "norm.scale", "embed_table", "static_anchors", "slots", "alibi_slopes"]
        decay_params = []
        no_decay_params = []
        for name, param in self.raw_model.named_parameters():
            if any(nd in name for nd in no_decay_patterns):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        print(f"  ✅ Param groups: {len(decay_params)} decayed, {len(no_decay_params)} no-decay")

        # ⚡ Fused AdamW — single kernel for optimizer step
        # Uses try/except instead of __code__ inspection (safe across PyTorch versions)
        use_fused = False
        if device == "cuda":
            try:
                self.optimizer = AdamW(
                    param_groups,
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    betas=(0.9, 0.95),
                    fused=True,
                )
                use_fused = True
                print("  ✅ Using fused AdamW optimizer (CUDA optimized)")
            except (TypeError, RuntimeError, AttributeError):
                pass
        
        if not use_fused:
            # ⚡ Phase 7: foreach=True — multi-tensor apply (2-3x faster than default on T4)
            # Falls back to default if foreach also not available
            try:
                self.optimizer = AdamW(
                    param_groups,
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    betas=(0.9, 0.95),
                    foreach=True,
                )
                print("  ✅ Using foreach AdamW (multi-tensor optimized)")
            except (TypeError, RuntimeError, AttributeError):
                self.optimizer = AdamW(
                    param_groups,
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    betas=(0.9, 0.95),
                )

        # ⚡ GradScaler for AMP (prevents gradient underflow in FP16).
        # bf16 has fp32's exponent range, so it needs no scaler and no skips.
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp and self.amp_dtype == torch.float16,
        ) if self.use_amp else None
        if self.use_amp:
            print(f"  ✅ AMP mixed precision enabled ({str(self.amp_dtype).replace('torch.', '')} Tensor Cores)")
        if self.use_parallel_forward:
            print("  ✅ Parallel forward enabled (Perception+Output batched, Core per-token)")

        self.scheduler = None
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        self.base_lr = learning_rate

        # Loss function
        self.loss_fn = ContinuumLoss(
            vocab_size=_base_model.config.vocab_size,
            pad_token_id=0,
            z_loss_weight=1e-4,
        )

        #        Monitoring
        self.sparsity_monitor = SparsityMonitor()
        self.global_step = 0
        self._optimizer_step_count = 0  # ⚡ Fix: track actual optimizer steps (not micro-steps)
        self._total_optimizer_steps = 1  # Set in train() — avoids division by zero before train() is called
        self.best_val_loss = float("inf")
        self._history_train_losses = []
        self._history_val_losses = []
        self._history_val_ppls = []
        self._history_epochs = []
        self.training_start_time = 0.0
        self.total_tokens_processed = 0

        os.makedirs(checkpoint_dir, exist_ok=True)

    @staticmethod
    def _curriculum_window_start(labels: torch.Tensor, seq_len: int) -> int:
        """Left offset of the training window that keeps every answer.

        Finds the last supervised (label != -100) position in the batch and
        returns the offset of a `seq_len`-wide window ending just after it.
        Returns 0 when the batch is short enough, or has no labels at all.
        """
        total = labels.shape[1]
        if total <= seq_len:
            return 0
        sup = labels != -100
        if not bool(sup.any()):
            return 0
        # Last supervised index per sample; padded samples contribute -1.
        idx = torch.arange(total, device=labels.device)
        last = torch.where(sup, idx, torch.full_like(idx, -1)).max(dim=1).values
        end = int(last.max().item()) + 1
        return max(0, min(end - seq_len, total - seq_len))

    def _verify_compiled(self) -> bool:
        """Run one tiny step through the compiled forward.

        Returns True when it works. On any failure the caller drops to eager,
        so a compiler bug costs seconds instead of a whole training run.
        """
        try:
            dev = self.device
            ids = torch.zeros(2, 16, dtype=torch.long, device=dev)
            with torch.no_grad(), torch.amp.autocast(
                "cuda", enabled=self.use_amp, dtype=self.amp_dtype
            ):
                out = self._fwd_train(ids, core_max_loops=1)
            _ = out["logits"].shape
            self.use_compiled = True
            print(f"  ✅ torch.compile active: {self.compile_mode} mode on forward_parallel")
            return True
        except Exception as e:
            print(f"  ⚠️ torch.compile failed at first call ({type(e).__name__}: {e}) — using eager")
            self._fwd_train = self._fwd_val = None
            self.use_compiled = False
            self.compile_mode = None
            return False

    def _warmup_lr(self, step: int):
        """Linear warmup of learning rate."""
        if step < self.warmup_steps:
            lr_scale = step / max(self.warmup_steps, 1)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.base_lr * lr_scale

    def _collect_ffn_gates(self) -> Optional[torch.Tensor]:
        """Collect the last forward pass's GatedShardFFN gate values.

        ⚡ FIX: the sparsity regularizer was dead code — train_step always passed
        ffn_gates=None, so ContinuumLoss's gate term never received gradients
        and the gates were never pushed toward 0/1. GatedShardFFN caches its
        gates WITH grad during training (self._last_gates); stack them across
        layers into the [B, L, K, n_layers] tensor the loss expects.
        """
        gate_lists: List[torch.Tensor] = []
        for block in (list(self.raw_model.perception_blocks) +
                      list(self.raw_model.core_blocks) +
                      list(self.raw_model.output_blocks)):
            ffn = getattr(block, "ffn", None)
            gates = getattr(ffn, "_last_gates", None) if ffn is not None else None
            if gates is not None:
                gate_lists.append(gates)
        if not gate_lists:
            return None
        # ⚡ FIX (ADL steps): on a full-ADL step the Core runs token by token, so
        # its FFN gates are [B, 1, K] while Perception/Output gates are [B, L, K].
        # torch.stack needs equal shapes. Keep only gates that match the first
        # layer's [B, L, K] shape — the sparsity term still covers every layer
        # of the parallel stages, and no step crashes.
        ref_shape = gate_lists[0].shape
        gate_lists = [g for g in gate_lists if g.shape == ref_shape]
        # Per-layer gates are [B, L, K]; stack on a trailing layer axis.
        return torch.stack(gate_lists, dim=-1)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        seq_len_curriculum: int = 64,
        accumulation_step: int = 1,
        total_accumulation_steps: int = 1,
        return_loss: Optional[bool] = None,
    ) -> Dict[str, float]:
        """
        Single training step with AMP mixed precision and gradient accumulation.

        Args:
            batch: Dict with 'input_ids' [B, L] and 'labels' [B, L]
            seq_len_curriculum: Current maximum sequence length
            accumulation_step: Current index (1-based) in the accumulation sequence
            total_accumulation_steps: Total number of accumulation steps
            return_loss: False skips the .item() sync on non-update micro-steps
                (train() only needs the loss on optimizer steps). None = always.

        Returns:
            Dict of loss values for logging
        """
        self.model.train()
        self.global_step += 1

        # ⚡ Phase 5: Determine optimizer step boundary first (used by LR warmup and logging)
        is_optimizer_step = accumulation_step == total_accumulation_steps

        # ⚡ FIX (curriculum window): the sequence-length curriculum used to
        # cut each sample from the RIGHT ([:, :L]). Chat samples carry the
        # assistant answer at the END, so a short L threw the answer away and
        # left every label at -100 — the whole first curriculum epoch trained
        # on nothing (NaN CE before the loss fix, empty-batch skips after it).
        # Pick ONE window that ends after the last supervised token of every
        # sample in the batch, so no answer is ever cut, while the window still
        # shrinks to `seq_len_curriculum` for the speed benefit.
        raw_labels = batch["labels"]
        win_start = self._curriculum_window_start(raw_labels, seq_len_curriculum)
        win_end = win_start + seq_len_curriculum
        input_ids = batch["input_ids"][:, win_start:win_end]
        labels = raw_labels[:, win_start:win_end]

        # ⚡ SPEED: check emptiness on the HOST before any GPU work. The old
        # loss did int((targets != -100).sum()) and the trainer read that back,
        # a device sync every micro-step. The curriculum window always keeps
        # the last supervised token, so the host check is exact.
        if raw_labels.device.type == "cpu":
            batch_has_supervised = bool((labels != -100).any())
        else:
            batch_has_supervised = None

        # Zero gradients at START of accumulation (before any early return, so
        # a skipped first micro-step cannot leave stale grads from last update).
        if accumulation_step == 1:
            self.optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()

        # ⚡ SPEED: agree on empty batches before the forward pass in DDP, so
        # every rank skips the same compute. One tiny all-reduce, as before.
        skip_empty = (batch_has_supervised is False)
        if self.is_ddp and batch_has_supervised is not None:
            import torch.distributed as _dist
            flag = torch.tensor(
                [1 if batch_has_supervised is False else 0],
                dtype=torch.int32, device=self.device,
            )
            _dist.all_reduce(flag, op=_dist.ReduceOp.MAX)
            skip_empty = bool(flag[0].item())
        if skip_empty:
            return {
                "loss": 0.0, "ce_loss": 0.0, "ponder_cost": 0.0,
                "sparsity_loss": 0.0, "memory_loss": 0.0, "n_loops": 0.0,
                "lr": self.optimizer.param_groups[0]["lr"], "throughput": 0.0,
                "empty_batch": 1.0,
            }

        # ⚡ SPEED: round batch length up to a fixed grid so torch.compile sees
        # a few shapes, not one per bucket length. Pads have input_id 0 and
        # label -100: the model excludes them from PMB and the loss, so every
        # real token gets the same math as the unpadded batch.
        if self.seq_len_align > 1:
            total_len = input_ids.shape[1]
            target_len = min(
                ((total_len + self.seq_len_align - 1) // self.seq_len_align)
                * self.seq_len_align,
                seq_len_curriculum,
            )
            if target_len > total_len:
                pad_n = target_len - total_len
                input_ids = torch.cat(
                    [input_ids, input_ids.new_zeros((input_ids.shape[0], pad_n))],
                    dim=1,
                )
                labels = torch.cat(
                    [labels, labels.new_full((labels.shape[0], pad_n), -100)],
                    dim=1,
                )

        # ⚡ SPEED: crop/pad on the HOST, then copy only the final batch to the
        # GPU. Host-side cropping needs no sync and moves less data.
        input_ids = input_ids.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)

        # ⚡ DDP: turn off gradient sync BEFORE forward for every micro-step
        # except the last one of an accumulation group. DDP reads this flag in
        # forward(), so setting it only before backward was too late.
        _skip_sync = self.is_ddp and not is_optimizer_step
        if _skip_sync:
            self.model.require_backward_grad_sync = False

        # ⚡ AMP: Forward pass in FP16 (Tensor Cores enabled)
        # ⚡ core_max_loops: 1 on the regular fast path; on scheduled full-ADL
        # steps (every adl_train_every-th optimizer step) None lets the Core
        # loop with halting so the halting head sees real CE trade-offs.
        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
            adl_step = (
                self.adl_train_every > 0
                and is_optimizer_step
                and (self._optimizer_step_count + 1) % self.adl_train_every == 0
            )
            loops = None if adl_step else 1
            if self.is_ddp:
                # Must go through the DDP __call__: that is what splits the
                # batch and synchronises gradients. The model's forward()
                # dispatch turns this into forward_parallel while training.
                result = self.model(input_ids, core_max_loops=loops)
            elif self._fwd_train is not None:
                result = self._fwd_train(input_ids, core_max_loops=loops)
            elif self.use_parallel_forward:
                result = self.raw_model.forward_parallel(input_ids, core_max_loops=loops)
            else:
                result = self.raw_model.forward(input_ids, core_max_loops=loops)
            logits = result["logits"]
            ponder_cost = result["ponder_cost"]

            # ⚡ FIX (off-by-one targets): ConversationalDataset ALREADY shifts
            # the targets — it builds input_ids = tokens[:-1] and
            # labels = tokens[1:]. Shifting a second time here trained the model
            # to predict token i+2 from position i while inference predicts i+1,
            # so the Kaggle checkpoint (2026-12-10) had a good teacher-forced
            # loss but produced garbage free-running text.
            shift_logits = logits
            shift_labels = labels

            # Compute loss
            losses = self.loss_fn(
                logits=shift_logits,
                targets=shift_labels,
                ponder_cost=ponder_cost,
                ffn_gates=self._collect_ffn_gates(),
            )

        # Gradient accumulation: average loss over accumulation steps
        loss_for_backward = losses["total"] / total_accumulation_steps

        # ⚡ FIX (DDP hang): every rank must take the SAME branch here. When one
        # rank skipped a micro-step (no supervised tokens, or a NaN/Inf loss)
        # and the other rank ran backward(), the rank that ran backward waited
        # forever inside the gradient all-reduce — the exact 600 s NCCL timeout
        # seen on Kaggle T4 x2. The skip decision is now agreed by all ranks
        # with one tiny all-reduce.
        #
        # ⚡ Phase 14: NaN/Inf safety check — CRITICAL for FP16 training stability.
        # If loss is NaN/Inf, skip backward() to prevent NaN gradients from
        # corrupting accumulated gradients from previous micro-steps.
        #
        # IMPORTANT: We do NOT call scaler.update() here — calling update() without
        # a prior scaler.step() would INCREASE the scale factor (GradScaler thinks
        # everything was fine), making the NEXT step more likely to overflow!
        # Instead, we just skip this step. On the next normal step, the scaler's
        # built-in inf/nan detection will handle scale reduction if needed.
        locally_nan = not bool(torch.isfinite(loss_for_backward))
        skip_nan = locally_nan
        if self.is_ddp:
            import torch.distributed as _dist
            flag = torch.tensor(
                [1 if locally_nan else 0],
                dtype=torch.int32, device=input_ids.device,
            )
            _dist.all_reduce(flag, op=_dist.ReduceOp.MAX)
            skip_nan = bool(flag[0].item())

        if skip_nan:
            # Log warning so user knows NaN was detected and handled
            print(f"  ⚠️ NaN/Inf loss at step {self.global_step} — skipping (scale factor will self-adjust)")
            if _skip_sync:
                self.model.require_backward_grad_sync = True
            # Skip backward — prevents NaN from corrupting accumulated gradients
            return {
                "loss": 0.0, "ce_loss": 0.0, "ponder_cost": 0.0,
                "sparsity_loss": 0.0, "memory_loss": 0.0, "n_loops": 0.0,
                "lr": self.optimizer.param_groups[0]["lr"], "throughput": 0.0,
            }

        # ⚡ AMP: Backward with GradScaler (prevents FP16 underflow)
        if self.scaler is not None:
            self.scaler.scale(loss_for_backward).backward()
        else:
            loss_for_backward.backward()

        if _skip_sync:
            self.model.require_backward_grad_sync = True

        # Track tokens processed (for throughput monitoring)
        B, L = input_ids.shape
        self.total_tokens_processed += B * L

        # Only clip and step at END of accumulation
        if is_optimizer_step:
            # ⚡ FIX: count this optimizer step and advance the LR schedule now
            # that the step is certain to run (see the note at the top).
            self._optimizer_step_count += 1
            self._warmup_lr(self._optimizer_step_count)
            if self.scheduler is not None and self._optimizer_step_count > self.warmup_steps:
                self.scheduler.step()
            # ⚡ AMP: Unscale gradients before clipping
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm, foreach=True
            )

            # ⚡ AMP: Optimizer step with scaler
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            # ⚡ CRITICAL FIX: fused AdamW (CUDA) updates weights in place without
            # bumping W_qkv.weight._version, so AnchorAttention's cached fused K/V
            # weight stayed frozen at its initial value for the whole run. Clear
            # the derived caches now so training, validation, reload and decode
            # all use the same trained K/V projection.
            _invalidate = getattr(self.raw_model, "invalidate_weight_caches", None)
            if _invalidate is not None:
                _invalidate()
            # ⚡ NOTE: scheduler.step() is called at the TOP of this block (in the
            # warmup/cosine section). Do NOT call it again here — double-stepping
            # the scheduler caused cosine decay to complete 2x too fast, hurting
            # model quality. This was a CRITICAL bug.

        # ⚡ FIX: Anneal on optimizer steps with correct total_steps
        # Before: called every micro-step with hardcoded 100000 → wrong schedule
        if is_optimizer_step:
            self.loss_fn.anneal_weights(self._optimizer_step_count, self._total_optimizer_steps)

        # ⚡ OPTIMIZE: Only call .item() (GPU→CPU sync) on log intervals.
        # Before: 5 × .item() per step × 5850 steps = 29,250 GPU syncs/epoch.
        # After: 1 × .item() per step (loss only) + 4 × .item() every 100 steps.
        # Saves ~90% of GPU synchronization overhead.
        should_log = is_optimizer_step and self.global_step % self.log_interval == 0
        gamma_monitor = self._monitor_gamma_gates() if should_log else {}

        # ⚡ SPEED: only sync for the loss value on optimizer steps (or when
        # the caller asks, e.g. the speed probe). Non-update micro-steps return
        # 0.0 and train() ignores them for the epoch average.
        want_loss = True if return_loss is None else bool(return_loss)
        loss_val = losses["total"].item() if (want_loss or should_log) else 0.0

        if should_log:
            return {
                "loss": loss_val,
                "ce_loss": losses["ce"].item(),
                "ponder_cost": losses["ponder"].item(),
                "sparsity_loss": losses["sparsity"].item(),
                "memory_loss": losses["memory"].item(),
                "n_loops": result["n_loops"],
                "lr": self.optimizer.param_groups[0]["lr"],
                "throughput": self.total_tokens_processed / max(time.time() - self.training_start_time, 1),
                **gamma_monitor,
            }
        else:
            # ⚡ Skip .item() for metrics only used for logging (not epoch averaging)
            return {
                "loss": loss_val,
                "ce_loss": 0.0, "ponder_cost": 0.0, "sparsity_loss": 0.0,
                "memory_loss": 0.0, "n_loops": 0.0,
                "lr": self.optimizer.param_groups[0]["lr"],
                "throughput": 0.0,
            }

    def _monitor_gamma_gates(self) -> Dict[str, float]:
        """Monitor GLT decay gate distribution for training stability (Section 18)."""
        gamma_means = []
        for block in (list(self.raw_model.perception_blocks) +
                      list(self.raw_model.core_blocks) +
                      list(self.raw_model.output_blocks)):
            if block.is_glt:
                # Get current bias values (which determine gamma via sigmoid)
                bias = block.mixer.W_gamma.bias.detach()
                gamma_means.append(torch.sigmoid(bias).mean().item())

        if not gamma_means:
            return {}

        avg_gamma = sum(gamma_means) / len(gamma_means)
        return {
            "gamma_mean": avg_gamma,
            "gamma_healthy": 0.1 < avg_gamma < 0.9,  # Neither collapsed to 0 nor saturated at 1
        }

    @torch.no_grad()
    def validate(
        self,
        val_loader,
        max_batches: int = 20,
    ) -> Dict[str, float]:
        """Validation loop.

        ⚡ FIX (dishonest val number): two problems made the printed val_loss
        describe a different task than the model's real quality.
          1. Only the FIRST `max_batches` batches were scored, and every bucket
             sampler here yields the SHORTEST samples first. The number covered
             the easy tail of the split only.
          2. The batch CE values were averaged per batch, not per token. A batch
             with 20 supervised tokens weighed the same as one with 400.
        This loop now strides over the WHOLE loader (every length bucket) and
        averages CE by supervised token count, so `val_loss` is the CE an
        ordinary sample sees. The checkpoint's "best" flag is chosen from it.
        """
        self.model.eval()
        total_ce_tokens = 0.0
        total_tokens = 0
        total_ce_sum = 0.0
        total_loops = 0.0
        n_batches = 0

        n_available = len(val_loader) if hasattr(val_loader, "__len__") else max_batches
        stride = max(1, n_available // max_batches) if max_batches else 1

        for batch_idx, batch in enumerate(val_loader):
            if n_batches >= max_batches:
                break
            if stride > 1 and batch_idx % stride != 0:
                continue

            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            # Use AMP for validation too (faster on T4)
            # ⚡ FIX: validate with the SAME core_max_loops the fast training path
            # uses (1). The old call passed no arg, so validation ran full-ADL
            # with the (possibly untrained) halting head — val_loops reported
            # 2+ loops for a model trained at 1 loop and val_loss diverged from
            # the training distribution.
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                if self.use_parallel_forward:
                    # ⚡ SPEED: reuse the compiled forward when torch.compile is
                    # active (validation used to run eager even when training
                    # was compiled). Same math, fewer Python/kernel launches.
                    if self._fwd_val is not None:
                        result = self._fwd_val(input_ids, core_max_loops=1)
                    else:
                        result = self.raw_model.forward_parallel(input_ids, core_max_loops=1)
                else:
                    result = self.raw_model.forward(input_ids, core_max_loops=1)
                logits = result["logits"]

                # ⚡ FIX (off-by-one targets): same alignment as _forward_step —
                # the dataset's labels are already shifted by one token.
                shift_logits = logits
                shift_labels = labels

                # ⚡ FIX: CrossEntropyLoss is NaN when every label is -100.
                # Skip such a batch instead of poisoning val_loss (and
                # math.exp of it → nan val_ppl).
                if not torch.any(shift_labels != -100):
                    continue

                ce = nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )

            # ⚡ OPTIMIZE: Call .item() once (was called twice for same tensor!)
            ce_val = ce.item()
            n_tok = int((shift_labels != -100).sum())
            total_ce_tokens += ce_val * n_tok
            total_ce_sum += ce_val
            total_tokens += n_tok
            total_loops += result["n_loops"]
            n_batches += 1

        # ⚡ DDP: each rank validates its own shard. Sum the totals so every
        # rank gets the same number (needed: they must agree on which epoch is
        # "best", or they save different checkpoints).
        if self.is_ddp:
            import torch.distributed as _dist
            t = torch.tensor([total_ce_tokens, float(total_tokens), total_ce_sum,
                              total_loops, float(n_batches)],
                             device=self.device if self.device == "cuda" else "cpu",
                             dtype=torch.float64)
            _dist.all_reduce(t, op=_dist.ReduceOp.SUM)
            total_ce_tokens, total_tokens, total_ce_sum, total_loops, n_batches = (
                t[0].item(), int(t[1].item()), t[2].item(), t[3].item(), int(t[4].item())
            )

        # Token-weighted CE: the loss an ordinary sample sees. val_ppl uses the
        # same number so per-token and per-reply perplexity stay consistent.
        if total_tokens == 0:
            val_loss = float("inf")
            val_ppl = float("inf")
        else:
            val_loss = total_ce_tokens / total_tokens
            # A diverged model can push val_loss past exp()'s range; report
            # inf instead of crashing training with OverflowError.
            try:
                val_ppl = math.exp(val_loss)
            except OverflowError:
                val_ppl = float("inf")

        # ⚡ REPORT: say how many batches the number covers.
        return {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "val_loops": total_loops / max(n_batches, 1),
            "val_batches": float(n_batches),
            "val_tokens": float(total_tokens),
        }

    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = 10,
        seq_len_start: int = 32,
        seq_len_end: int = 512,
        seq_len_warmup_epochs: int = 3,
        grad_accum_steps: int = 4,
    ):
        """
        Full training loop with sequence-length curriculum and gradient accumulation.

        Sequence-length curriculum (Section 18):
        - Start with short sequences (32 tokens)
        - Progressively increase to full length (512 tokens)
        - This stabilizes early training and reduces compute cost

        Gradient accumulation:
        - Accumulates gradients over `grad_accum_steps` batches
        - Effective batch size = batch_size x grad_accum_steps
        - Reduces memory pressure while maintaining large effective batch

        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            num_epochs: Number of training epochs
            seq_len_start: Starting sequence length for curriculum
            seq_len_end: Final sequence length
            seq_len_warmup_epochs: Epochs over which to linearly ramp sequence length
            grad_accum_steps: Number of batches to accumulate gradients over
        """
        # ⚡ FIX: a fresh train() call must not inherit schedule state from an
        # earlier train_step() run (the notebook speed probe runs micro/optimizer
        # steps before train()). Restore the base LR on every param group so the
        # cosine scheduler is created from the true base LR, and reset counters
        # and loss weights.
        for group in self.optimizer.param_groups:
            group["lr"] = self.base_lr
        self._optimizer_step_count = 0
        self.global_step = 0
        self.total_tokens_processed = 0
        self._swa_state = None
        self._swa_count = 0

        total_steps = len(train_loader) * num_epochs
        # ⚡ FIX: Count optimizer steps exactly, including the flushed partial
        # accumulation group at the end of each epoch (train() steps once per
        # group even when len(train_loader) is not a multiple of grad_accum).
        # Floor division undercounted the cosine schedule's horizon.
        steps_per_epoch = math.ceil(len(train_loader) / max(1, grad_accum_steps))
        self._total_optimizer_steps = max(1, steps_per_epoch * num_epochs)
        # Reset the annealed loss weights to their step-0 values.
        self.loss_fn.anneal_weights(0, self._total_optimizer_steps)

        # ⚡ FIX: cap warmup at 25% of the run. The Kaggle config asks for
        # warmup_steps=500 on a ~1080-optimizer-step run — 46% of the whole
        # schedule spent ramping up, so the model does almost all its training
        # below full learning rate. A capped warmup keeps the early-stability
        # benefit (the effective batch is large) and gives the cosine schedule
        # room to actually run.
        warmup_cap = max(1, int(self._total_optimizer_steps * 0.25))
        if self.warmup_steps > warmup_cap:
            print(f"  ⚡ Warmup capped: {self.warmup_steps} → {warmup_cap} steps "
                  f"(25% of {self._total_optimizer_steps} optimizer steps)")
            self.warmup_steps = warmup_cap

        # ⚡ FIX: the sequence-length ramp must FINISH before the run ends.
        # With the old defaults (3 warmup epochs) on a 2-epoch run, epoch 2
        # reached only L≈192 of the 512 target — long sequences were never
        # trained at all.
        if num_epochs > 1:
            seq_len_warmup_epochs = max(1, min(seq_len_warmup_epochs, num_epochs - 1))
        # ⚡ FIX: Create CosineAnnealingLR — was NEVER created!
        # Without this, LR stayed flat at base_lr after warmup → worse final convergence.
        # Cosine decay from base_lr to 1% of base_lr over remaining steps after warmup.
        decay_steps = max(1, self._total_optimizer_steps - self.warmup_steps)
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=decay_steps, eta_min=self.base_lr * 0.01
        )

        print(f"Starting training: {num_epochs} epochs, ~{total_steps} steps")
        print(f"  Optimizer steps: ~{self._total_optimizer_steps} (grad_accum={grad_accum_steps})")
        print(f"  LR schedule: warmup({self.warmup_steps}) → cosine decay → {self.base_lr * 0.01:.2e}")
        print(f"Model: {self.raw_model.num_params:,} parameters")
        print(f"Device: {self.device}")
        mode = "Parallel (Phase 2)" if self.use_parallel_forward else "Sequential"
        print(f"Forward mode: {mode}")
        print(f"ADL training: {'every %d optimizer steps' % self.adl_train_every if self.adl_train_every else 'off (fast-path ponder prior only)'}")
        if self.use_compiled:
            print(f"Compile mode: {self.compile_mode}")
        # batch_size may come from DataLoader.batch_size OR batch_sampler.batch_size (bucket sampler)
        if hasattr(train_loader, 'batch_sampler') and train_loader.batch_sampler is not None and hasattr(train_loader.batch_sampler, 'batch_size'):
            dl_batch_size = train_loader.batch_sampler.batch_size
        else:
            dl_batch_size = getattr(train_loader, 'batch_size', None)
        if dl_batch_size is not None:
            print(f"Gradient accumulation: {grad_accum_steps} steps, "
                  f"effective batch = {dl_batch_size * grad_accum_steps}")
        else:
            print(f"Gradient accumulation: {grad_accum_steps} steps")

        self.training_start_time = time.time()

        for epoch in range(num_epochs):
            epoch_start = time.time()
            epoch_loss = 0.0
            epoch_steps = 0

            # Sequence length curriculum
            if epoch < seq_len_warmup_epochs:
                progress = epoch / max(seq_len_warmup_epochs, 1)
                seq_len = int(seq_len_start + (seq_len_end - seq_len_start) * progress)
            else:
                seq_len = seq_len_end

                # ⚡ Phase 5: Only GC at epoch start (not both start AND end)
            if self.device == "cuda":
                torch.cuda.empty_cache()
                # ⚡ Also empty CUDA caching allocator to prevent fragmentation over long runs
                torch.cuda.synchronize()

            # ⚡ DDP: reshuffle each rank's batch order per epoch.
            if hasattr(train_loader, "batch_sampler") and hasattr(
                    train_loader.batch_sampler, "set_epoch"):
                train_loader.batch_sampler.set_epoch(epoch)

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} (L={seq_len})",
                        disable=self.rank != 0)
            n_batches = len(train_loader)
            for batch_idx, batch in enumerate(pbar):
                accum_idx = (batch_idx % grad_accum_steps) + 1
                # ⚡ FIX: flush the last, partial accumulation group instead of
                # dropping it. When len(train_loader) is not a multiple of
                # grad_accum_steps, those trailing micro-batches used to be
                # thrown away (their gradients were zeroed by the next epoch's
                # first micro-step), so their data never reached the weights.
                # ⚡ FIX (gradient scale): the flushed group holds only
                # `accum_idx` micro-batches, so divide its loss by that real
                # count, not by the full grad_accum_steps. Before, the last
                # group of every epoch produced gradients that were too small.
                group_size = grad_accum_steps
                if batch_idx == n_batches - 1 and accum_idx != grad_accum_steps:
                    group_size = accum_idx
                    accum_idx = grad_accum_steps
                metrics = self.train_step(
                    batch,
                    seq_len_curriculum=seq_len,
                    accumulation_step=accum_idx,
                    total_accumulation_steps=group_size,
                    return_loss=accum_idx == grad_accum_steps,
                )
                # ⚡ FIX: NaN-skip steps return loss 0.0 sentinel — excluding them
                # keeps epoch_loss an honest average instead of diluting with 0.0.
                if metrics["loss"] != 0.0 or metrics["ce_loss"] != 0.0:
                    epoch_loss += metrics["loss"]
                    epoch_steps += 1

                # Update progress bar after each optimizer step
                if accum_idx == grad_accum_steps and self.global_step % self.log_interval == 0:
                    pbar.set_postfix({
                        "loss": f"{metrics['loss']:.3f}",
                        "ce": f"{metrics['ce_loss']:.3f}",
                        "loops": f"{metrics['n_loops']:.1f}",
                        "gamma": f"{metrics.get('gamma_mean', 0):.2f}",
                        "tok/s": f"{metrics.get('throughput', 0):.0f}",
                    })

            # End of epoch
            avg_loss = epoch_loss / max(epoch_steps, 1)
            epoch_time = time.time() - epoch_start

            # Validation. 40 batches (was 20) over a shuffled loader: enough
            # samples to mean something, still fast between epochs.
            val_metrics = self.validate(val_loader, max_batches=40)
            val_loss = val_metrics["val_loss"]

            # ⚡ FIX: Actually populate history (was never being appended to!)
            self._history_train_losses.append(avg_loss)
            self._history_val_losses.append(val_loss)
            self._history_val_ppls.append(val_metrics["val_ppl"])
            self._history_epochs.append(epoch + 1)

            print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, val_loss={val_loss:.4f}, "
                  f"val_ppl={val_metrics['val_ppl']:.1f}, "
                  f"val_batches={val_metrics.get('val_batches', 0):.0f}, "
                  f"loops={val_metrics['val_loops']:.1f}, "
                  f"time={epoch_time:.0f}s, "
                  f"{self.total_tokens_processed/max(time.time()-self.training_start_time, 1):.0f} tok/s")

            # Checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            self.save_checkpoint(epoch, is_best=is_best)

            # ⚡ QUALITY (SWA): snapshot weights at the end of each of the last
            # `swa_last_epochs` epochs. Averaged and validated after the loop.
            if self.use_swa and epoch >= num_epochs - self.swa_last_epochs:
                self._accumulate_swa()

        # ⚡ QUALITY (SWA): validate the averaged weights once. Keep them only
        # if they beat the best single-epoch validation loss.
        if self._swa_count > 0:
            self._finish_swa(val_loader)

        # ⚡ Real throughput numbers — needed to answer "how long does it take".
        total_time = time.time() - self.training_start_time
        print(f"\nTraining done: {total_time/60:.1f} min, "
              f"{self.total_tokens_processed:,} tokens, "
              f"{self.total_tokens_processed/max(total_time, 1):,.0f} tokens/s, "
              f"{total_time/max(self._optimizer_step_count, 1)*1000:.0f} ms/optimizer step")

        return {
            "train_losses": self._history_train_losses,
            "val_losses": self._history_val_losses,
            "val_ppls": self._history_val_ppls,
            "epochs": self._history_epochs,
        }

    def _accumulate_swa(self):
        """Add the current weights to the CPU SWA running sum (fp32)."""
        sd = self.raw_model.state_dict()
        if self._swa_state is None:
            self._swa_state = {
                k: v.detach().float().cpu().clone()
                for k, v in sd.items() if v.is_floating_point()
            }
            self._swa_count = 1
            return
        for k, v in sd.items():
            if k in self._swa_state:
                self._swa_state[k].add_(v.detach().float().cpu())
        self._swa_count += 1
        print(f"  📦 SWA: {self._swa_count} snapshots collected")

    def _finish_swa(self, val_loader):
        """Validate the averaged weights; keep them if they are better."""
        avg = {k: v / self._swa_count for k, v in self._swa_state.items()}
        # Backup the current weights on CPU so a worse average is rolled back.
        live = self.raw_model.state_dict()
        backup = {k: v.detach().cpu().clone() for k, v in live.items()
                  if k in avg}
        cur = dict(live)
        with torch.no_grad():
            for k, v in avg.items():
                cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))
        _invalidate = getattr(self.raw_model, "invalidate_weight_caches", None)
        if _invalidate is not None:
            _invalidate()
        swa_metrics = self.validate(val_loader, max_batches=40)
        swa_loss = swa_metrics["val_loss"]
        print(f"  📦 SWA validation: val_loss={swa_loss:.4f}, val_ppl={swa_metrics['val_ppl']:.1f} "
              f"(best single epoch: {self.best_val_loss:.4f})")
        if swa_loss < self.best_val_loss:
            self.best_val_loss = swa_loss
            self.save_checkpoint(self._history_epochs[-1] - 1, is_best=True)
            print("  ✅ SWA weights kept as best_model.pt")
        else:
            with torch.no_grad():
                for k, v in backup.items():
                    cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))
            if _invalidate is not None:
                _invalidate()
            print("  ↩️  SWA average was not better — kept the best single-epoch weights")
        self._swa_state = None

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        # ⚡ FIX: Handle torch.compile — access original module for state_dict and config
        # When model is compiled, self.model is an OptimizedModule wrapper.
        # state_dict() works but .config attribute is on the original module.
        orig_model = self.raw_model
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": orig_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": orig_model.config,
        }

        # ⚡ DDP: all ranks hold identical weights — only rank 0 writes.
        if self.rank != 0:
            return

        path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pt")
        torch.save(checkpoint, path)

        # ⚡ DISK: keep only the newest epoch file. One checkpoint is ~1.1 GiB
        # (weights + AdamW state). Kaggle's /kaggle/working holds 20 GiB, and a
        # 12-epoch run saved 13 epoch files + best_model.pt (~16 GiB). A full
        # disk makes torch.save fail mid-training and loses the run. The best
        # model is kept in its own file, so nothing needed is removed.
        keep_name = os.path.basename(path)
        for name in os.listdir(self.checkpoint_dir):
            if (name.startswith("checkpoint_epoch_") and name.endswith(".pt")
                    and name != keep_name):
                try:
                    os.remove(os.path.join(self.checkpoint_dir, name))
                except OSError:
                    pass

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f"  → Best model saved (val_loss={self.best_val_loss:.4f})")

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cpu") -> "ContinuumTrainer":
        """Resume training from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        from continuum.model.model import ContinuumModel
        model = ContinuumModel(checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])

        trainer = cls(model, device=device)
        trainer.global_step = checkpoint["global_step"]
        trainer.best_val_loss = checkpoint["best_val_loss"]
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return trainer
