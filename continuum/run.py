"""
Continuum SLM — Main Entry Point.

Usage:
    # Chat UI (demo mode)
    python run.py chat --demo

    # Chat UI with model
    python run.py chat --model checkpoints/best_model.pt

    # Train the model
    python run.py train --data data/corpus.txt --epochs 10

    # Tokenizer training
    python run.py tokenize --train data/corpus.txt --save tokenizer.json
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cmd_chat(args):
    """Launch the chat UI."""
    # ⚡ FIX: --model and --demo were parsed but never used — the server always
    # fell back to its own checkpoint discovery. Wire them through the env vars
    # the UI already respects (NEURON_MODEL_PATH / NEURON_DEMO).
    if args.demo:
        os.environ["NEURON_DEMO"] = "1"
    if args.model:
        os.environ["NEURON_MODEL_PATH"] = args.model
    from continuum.ui.app import app
    print(f"Starting Continuum Chat on http://{args.host}:{args.port}")
    print("Open this URL on your phone to chat!")
    if args.demo:
        print("Running in DEMO mode (no model loaded)")
    app.run(host=args.host, port=args.port, debug=args.debug)


def cmd_train(args):
    """Train the model."""
    import torch
    from continuum.model.model import create_continuum_nano
    from continuum.training.trainer import ContinuumTrainer
    from continuum.tokenizer.bpe import ContinuumTokenizer

    print("=" * 60)
    print("Continuum SLM Training")
    print("=" * 60)

    # Load or create tokenizer
    if args.tokenizer and os.path.exists(args.tokenizer):
        print(f"Loading tokenizer from {args.tokenizer}")
        tokenizer = ContinuumTokenizer.load(args.tokenizer)
    else:
        print("Creating new tokenizer...")
        tokenizer = ContinuumTokenizer(vocab_size=8000)
        if args.data and os.path.exists(args.data):
            print(f"Training tokenizer on {args.data}")
            with open(args.data, "r") as f:
                texts = [line.strip() for line in f if line.strip()]
            tokenizer.train(texts, verbose=True)
            if args.tokenizer:
                tokenizer.save(args.tokenizer)

    # Create model
    # ⚡ FIX: size the vocabulary to the tokenizer that will actually be used.
    # The model was always built with the nano default (8000 ids) even when
    # `--tokenizer` loaded a different one, so a big chunk of the output
    # projection computed logits for token IDs that can never appear.
    vocab = max(getattr(tokenizer, "vocab_size_actual", 259), 259)
    print(f"Creating Continuum-Nano model (~5M params, vocab={vocab})...")
    model = create_continuum_nano(vocab_size=vocab)
    print(f"Model: {model.num_params:,} parameters")

    # Create trainer
    trainer = ContinuumTrainer(
        model=model,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
    )

    # Load data
    print(f"Loading training data from {args.data}")

    # ⚡ FIX: conversational JSONL support. The model is a CHAT model — it is
    # trained on the <|user|>…<|assistant|>…<|end|> template with the loss
    # masked to assistant tokens only. The old CLI accepted only plain text
    # lines, so `run.py train --data chat.jsonl` fed raw JSON braces to the
    # model and produced a model that could not answer questions at all.
    # Any .jsonl / .json path now goes through the same pipeline the Kaggle
    # notebook uses.
    is_jsonl = args.data.lower().endswith((".jsonl", ".json"))
    if is_jsonl:
        from continuum.conversation.dataset import ConversationalDataset

        ds = ConversationalDataset(tokenizer, max_seq_len=args.seq_len_end)
        ds.load_from_jsonl(args.data)
        if not ds.samples:
            raise SystemExit(
                f"No usable conversations in {args.data} — expected one JSON "
                'object per line: {"conversation": [{"role": "user", ...}, '
                '{"role": "assistant", ...}]}'
            )
        pairs = [(torch.tensor(a, dtype=torch.long), torch.tensor(b, dtype=torch.long))
                 for a, b in ds.samples]
    else:
        with open(args.data, "r") as f:
            texts = [line.strip() for line in f if line.strip()]

        # Tokenize
        print("Tokenizing dataset...")
        pairs = []
        for text in texts:
            tokens = tokenizer.encode_with_special(text, add_bos=True, add_eos=True)
            ids = torch.tensor(tokens[:-1], dtype=torch.long)
            # Labels are the shifted tokens — next-token prediction targets.
            pairs.append((ids, torch.tensor(tokens[1:], dtype=torch.long)))

    # Create DataLoaders producing {"input_ids", "labels"} dicts.
    # ⚡ FIX: trainer.train_step() reads batch["input_ids"], but TensorDataset yielded
    # plain tuples — `python run.py train` crashed instantly with TypeError.
    from torch.utils.data import DataLoader, Dataset
    from torch.nn.utils.rnn import pad_sequence

    class _TextDataset(Dataset):
        def __init__(self, sequences):
            self.sequences = sequences

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            ids, labels = self.sequences[idx]
            return {"input_ids": ids.clone(), "labels": labels.clone()}

    def _collate(batch):
        input_ids = pad_sequence(
            [b["input_ids"] for b in batch], batch_first=True, padding_value=0
        )
        # ⚡ FIX: pad LABELS with -100 (the loss ignore_index), not 0 — otherwise
        # every padded position teaches the model to predict <pad>.
        labels = pad_sequence(
            [b["labels"] for b in batch], batch_first=True, padding_value=-100
        )
        return {"input_ids": input_ids, "labels": labels}

    # Train/val split on the encoded list (before padding)
    val_size = max(1, len(pairs) // 10)
    train_ds = _TextDataset(pairs[:-val_size])
    val_ds = _TextDataset(pairs[-val_size:])
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=args.workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        collate_fn=_collate,
        num_workers=args.workers,
    )

    print(f"Train: {len(train_ds)} sequences, Val: {len(val_ds)} sequences")
    print("Starting training...")

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        seq_len_start=args.seq_len_start,
        seq_len_end=args.seq_len_end,
        grad_accum_steps=args.grad_accum,
    )

    print("Training complete!")
    # ⚡ FIX: do NOT save the last-epoch weights as "best". train() already
    # saved best_model.pt for the epoch with the lowest validation loss;
    # overwriting it here with the final epoch threw that best model away.


def cmd_tokenize(args):
    """Train or use the tokenizer."""
    from continuum.tokenizer.bpe import ContinuumTokenizer

    if args.train:
        print(f"Training tokenizer on {args.train}...")
        with open(args.train, "r") as f:
            texts = [line.strip() for line in f if line.strip()]

        tokenizer = ContinuumTokenizer(vocab_size=args.vocab_size)
        tokenizer.train(texts, verbose=True)

        save_path = args.save or "tokenizer.json"
        tokenizer.save(save_path)
        print(f"Tokenizer saved to {save_path} (vocab: {tokenizer.vocab_size_actual})")

    elif args.encode:
        tokenizer = ContinuumTokenizer.load(args.load or "tokenizer.json")
        tokens = tokenizer.encode(args.encode)
        print(f"Encoded: {tokens}")
        print(f"Decoded: {tokenizer.decode(tokens)}")

    elif args.decode:
        tokenizer = ContinuumTokenizer.load(args.load or "tokenizer.json")
        ids = [int(x) for x in args.decode.split(",")]
        print(f"Decoded: {tokenizer.decode(ids)}")


def cmd_bench(args):
    """Measure training speed and project the full run time.

    Builds the chosen tier, runs real train steps, and prints tokens/s plus a
    projected time for the given dataset size and sequence-length curriculum.
    Works on CPU and CUDA with the same code path the trainer uses.
    """
    import time
    import torch
    from continuum.model import model as models
    from continuum.training.trainer import ContinuumTrainer

    tiers = {
        "nano": models.create_continuum_nano,
        "small": models.create_continuum_small,
        "medium": models.create_continuum_medium,
        "max": models.create_continuum_max,
    }
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available — using CPU")
        device = "cpu"

    print("=" * 60)
    print(f"Continuum SLM — speed benchmark ({args.tier}, {device})")
    print("=" * 60)
    model = tiers[args.tier](vocab_size=args.vocab_size)
    print(f"Model: {model.num_params:,} parameters")

    trainer = ContinuumTrainer(
        model=model, device=device, compile_model=args.compile,
        checkpoint_dir=args.checkpoint_dir, log_interval=10 ** 9,
    )

    B, L = args.batch_size, args.seq_len
    ids = torch.randint(0, args.vocab_size, (B, L))
    labels = ids.clone()
    labels[:, : max(1, L // 3)] = -100
    batch = {"input_ids": ids, "labels": labels}

    for _ in range(2):  # warmup: allocator, cudnn autotune, compile
        trainer.train_step(batch, seq_len_curriculum=L, accumulation_step=1)
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(args.steps):
        step = (i % args.grad_accum) + 1
        trainer.train_step(batch, seq_len_curriculum=L, accumulation_step=step)
    if device == "cuda":
        torch.cuda.synchronize()
    per_micro = (time.perf_counter() - t0) / args.steps

    tok_per_s = B * L / per_micro
    print(f"\nPer micro-batch: {per_micro*1000:.0f} ms  (batch {B}, seq {L})")
    print(f"Throughput: {tok_per_s:,.0f} tokens/s "
          f"= {tok_per_s*6*model.num_params/1e12:.1f} TFLOP/s (6*N estimate)")
    print(f"Per token: {per_micro/(B*L)*1e6:.0f} us")

    # Projection over the real curriculum: same formula as trainer.train().
    micro_per_epoch = max(1, args.samples // B)
    print(f"\nProjection for {args.samples:,} samples/epoch, "
          f"grad_accum={args.grad_accum}, {args.epochs} epochs:")
    total = 0.0
    for e in range(args.epochs):
        ep_len = args.seq_len  # measured at the requested length
        if args.curriculum:
            warm = max(1, args.epochs - 1) if args.epochs > 1 else 1
            ep_len = int(args.seq_len_start + (args.seq_len_end - args.seq_len_start)
                         * (e / warm if e < warm else 1.0))
            ep_len = min(ep_len, args.seq_len_end)
        # Micro-batches at this length cost ~per_micro * (ep_len / seq_len)
        ep_time = micro_per_epoch * per_micro * (ep_len / L)
        total += ep_time
        print(f"  Epoch {e+1}: seq_len={ep_len}, ~{micro_per_epoch} micro-batches, "
              f"~{ep_time/60:.1f} min")
    print(f"  TOTAL: ~{total/60:.1f} min ({total/3600:.1f} h)")
    print("  (excludes validation, checkpoint saves and data loading)")


def main():
    parser = argparse.ArgumentParser(description="Continuum SLM")
    subparsers = parser.add_subparsers(dest="command", help="Command")

    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Launch chat UI")
    chat_parser.add_argument("--host", default="0.0.0.0")
    chat_parser.add_argument("--port", type=int, default=5000)
    chat_parser.add_argument("--demo", action="store_true", help="Demo mode (no model)")
    chat_parser.add_argument("--debug", action="store_true")
    chat_parser.add_argument("--model", help="Model checkpoint path")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--data", required=True, help="Training data file")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch_size", type=int, default=8)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--weight_decay", type=float, default=0.1)
    train_parser.add_argument("--seq_len_start", type=int, default=32)
    train_parser.add_argument("--seq_len_end", type=int, default=512)
    train_parser.add_argument("--tokenizer", help="Tokenizer path (save/load)")
    train_parser.add_argument("--checkpoint_dir", default="checkpoints")
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument(
        "--grad_accum", type=int, default=4,
        help="Micro-batches per optimizer step (bigger = larger effective batch)",
    )
    train_parser.add_argument(
        "--workers", type=int, default=0,
        help="DataLoader worker processes (0 = load in the main process)",
    )

    # Bench command
    bench_parser = subparsers.add_parser("bench", help="Measure training speed")
    bench_parser.add_argument("--tier", default="max",
                              choices=["nano", "small", "medium", "max"])
    bench_parser.add_argument("--batch_size", type=int, default=24)
    bench_parser.add_argument("--seq_len", type=int, default=128)
    bench_parser.add_argument("--steps", type=int, default=10)
    bench_parser.add_argument("--grad_accum", type=int, default=4)
    bench_parser.add_argument("--samples", type=int, default=46800,
                              help="Training samples per epoch (Alpaca train split = 46800)")
    bench_parser.add_argument("--epochs", type=int, default=3)
    bench_parser.add_argument("--vocab_size", type=int, default=3840)
    bench_parser.add_argument("--device", default="cpu")
    bench_parser.add_argument("--compile", action="store_true")
    bench_parser.add_argument("--checkpoint_dir", default="/tmp/continuum_bench")
    bench_parser.add_argument("--curriculum", action="store_true", default=True)
    bench_parser.add_argument("--seq_len_start", type=int, default=64)
    bench_parser.add_argument("--seq_len_end", type=int, default=128)

    # Tokenizer command
    tok_parser = subparsers.add_parser("tokenize", help="Tokenizer operations")
    tok_parser.add_argument("--train", help="Corpus to train tokenizer on")
    tok_parser.add_argument("--vocab_size", type=int, default=8000)
    tok_parser.add_argument("--save", help="Save path")
    tok_parser.add_argument("--load", help="Load path")
    tok_parser.add_argument("--encode", help="Text to encode")
    tok_parser.add_argument("--decode", help="Comma-separated IDs to decode")

    args = parser.parse_args()

    if args.command == "chat":
        cmd_chat(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "tokenize":
        cmd_tokenize(args)
    elif args.command == "bench":
        cmd_bench(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
