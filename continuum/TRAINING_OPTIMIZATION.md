# Continuum 100M — training speed + reply quality plan

Scope: fresh 100M Continuum-Max on Kaggle T4 x2, 6 epochs, seq 128→384,
`adl_train_every=4`, SWA, fixed 120-item eval. This note records the research
and what was actually changed. GPU gains are **not measured** here: the local
machine is CPU-only. Run the speed probe on Kaggle to verify them.

## 1. Implemented in code (math-preserving for real tokens)

| Change | Why | Where |
|---|---|---|
| DDP `find_unused_parameters=False` + exact-zero graph anchor | Fast training steps skip the halting head; PMB write params are only used by inference. A `p.sum() * 0.0` term gives them zero gradients, so DDP does not walk the autograd graph for unused params every step. Loss and non-zero gradients do not change. | `model.py::_fast_path_zero_anchor`, `ddp.py` |
| Sync-free loss | Replaced `int((targets != -100).sum())` + mean CE with `reduction="sum"` divided by an on-device count. Same CE value/gradients, no GPU→CPU sync. All-ignore batches stay finite zero. | `losses.py` |
| Host-side empty-batch check | The trainer checks labels on the host before the forward pass. Empty batches skip all GPU work. DDP ranks still agree with one small all-reduce before forward. | `trainer.py::train_step` |
| Loss `.item()` only on optimizer steps | Non-update micro-steps return 0.0; `train()` only averages optimizer-step losses. Direct callers still get the loss by default. | `trainer.py` |
| Batch-length grid (32) + Dynamo cache 64 | Bucket batches had hundreds of distinct lengths, so `torch.compile` could hit its cache limit and fall back to eager. Rounding batch length up to a 32-token grid gives ~12 shapes per curriculum stage. Single-GPU compile now sets the same cache limit as DDP. | `trainer.py` |
| Padding excluded from PMB readout | Padding tokens changed the PMB query mean, so the same reply saw different memory in different batches. Input id `0` (pad) is now masked out; no-pad inputs get the old mean. This also makes the length grid safe. Tested: padded vs unpadded real-token logits and PMB readouts are exactly equal on nano. | `model.py::_get_pmb_readouts` |
| DDP/CLI defaults fixed | CLI argparse defaults overrode the tuned recipe (64→128, batch 24). They now match `DEFAULTS`; v4 cache default length is 512. | `ddp.py` |

Not changed: FP16 AMP + GradScaler, fused AdamW, foreach AdamW, bucketed
sampler, `prefetch_factor`, `pin_memory`, SDPA attention, SWA selection, and
the cosine schedule. These were already present and are evidence-backed.

## 2. Implemented reply-quality changes

- **Stronger data cleaning** (`mix.py`): drops empty/control-char junk,
  placeholder text, HTML, answers that repeat the user, degenerate repeated
  words, and low-diversity long answers. Tool turns are kept only when the
  text equals the safe calculator result for the preceding `calc(...)` call.
- **Canonical deduplication** (`mix.py`, `dataset.py`): case, punctuation and
  whitespace are ignored, but letters, Unicode marks (Devanagari) and math
  operators are kept, so `2+2` and `22` do not collide.
- **Richer synthetic data** (`synthetic.py`):
  - tool maths adds multi-step totals, discounts, 4-number sums and
    speed × time questions;
  - memory dialogs now ask for the lucky number (it used to be unused context);
  - coding fallback writes real add/subtract/multiply/max/min functions
    instead of a function that returns `x`;
  - Hindi/Hinglish uses natural single, two and three-turn Q&A instead of the
    old `(sawal N)` suffix; the Hindi bucket now dedupes to ~90% of target
    instead of underfilling heavily;
  - facts bank expanded; general fallback no longer appends `(item N)` filler.
- **Greedy decoding fix** (`engine.py`, `manager.py`): `temperature=0.0` now
  picks the argmax exactly, and the manager no longer replaces `0.0` with its
  default 0.7. Use greedy/0.3 for maths, code and tool calls; 0.6–0.8 for chat.
- **Eval-aware workflow**: keep the 120-item set as a final report only. The
  current set overlaps synthetic templates and simple facts, so treat small
  score changes as noise and do not add eval questions to training. Mine wrong
  items into *disjoint* v5 examples after each run.

## 3. Research findings — speed (ranked by expected value)

1. **Remove GPU syncs in the step loop.** PyTorch's tuning guide warns that
   `.item()`/`int(tensor)` break asynchronous execution. We removed the loss
   count sync, moved empty checks to the host and stopped reading loss on
   micro-steps. A NaN-check sync remains for safety.
2. **Keep `torch.compile` actually compiled.** Bucket lengths caused many
   recompiles. The 32-token grid plus cache limit 64 targets that. Verify on
   Kaggle with `TORCH_LOGS=recompiles`; if recompiles still dominate, profile
   `dynamic=True` or `mode="reduce-overhead"`, but check VRAM and warmup time —
   CUDA graphs can OOM on T4.
3. **DDP unused-parameter tracking is pure overhead here.** We removed it with
   zero-gradient anchors. Keep `gradient_as_bucket_view=True` and
   `broadcast_buffers=False`.
4. **Attention is already SDPA.** FlexAttention is used only under compile.
   T4 is Turing: it has FP16 Tensor Cores, **not** TF32/BF16 Tensor Cores, so
   TF32 flags do nothing there. Confirm SDPA runs the memory-efficient backend
   in a profiler.
5. **Padding waste is already low** via the bucket sampler. Sequence packing
   can give big wins on SFT, but it needs block-diagonal attention, position
   reset and loss boundary masks. Naive packing leaks across examples. This
   custom model also carries GLT/PMB state, so packing needs more work and is
   **not** enabled blindly.
6. **Gradient accumulation is a memory tool, not a speed tool.** Recent work
   shows small batches are often more compute-efficient and accumulation is
   wasteful. Current effective batch is 16 × 4 = 64 per rank (128 on 2 GPUs).
   If the speed probe shows spare VRAM, test a larger physical batch with fewer
   accumulation steps and retune LR on validation. Do not assume linear LR
   scaling.
7. **Do not enable activation checkpointing for speed** unless memory forces
   it; recompute costs ~5–10%+. The GLT scan already auto-checkpoints only
   when shape memory is large.
8. Validation is small (40 strided batches/epoch); compiling it is optional
   and can trigger a separate inference graph, so it was left unchanged.

## 4. Research findings — quality (ranked by expected value)

1. **Cleaned, verified data beats more noisy data.** Tool-data studies show
   validated traces outperform larger unverified sets; dedup and filtering
   improve diversity and reduce memorisation. Implemented above.
2. **Keep the recipe stable and tune LR/batch on validation.** Peak LR 3e-4,
   warmup capped at 25%, cosine to 1%, SWA of the last 2 epochs kept only when
   validation improves. A small LR sweep (e.g. 2e-4, 3e-4, 5e-4) and a
   physical-batch comparison are the next controlled experiments.
3. **WSD/trapezoidal LR and broader checkpoint averaging** (last 3–5
   checkpoints, weighted average) are reasonable next experiments; evidence
   at 100–200M is positive but not universal. Cosine + SWA is the safe
   baseline; do not change several recipe parts at once.
4. **Muon/NorMuon** shows strong small-model efficiency (124M/350M evidence,
   ~2x step-efficiency claims in some settings) but is a larger optimizer
   change. Standard use is Muon for hidden 2-D matrices and AdamW for
   embeddings/head/norms/custom gates. Not enabled; A/B it later.
5. **QK-norm** is a low-cost stability aid (largest single arch gain in one
   2025 small-model ablation), but this model caches anchor K/V through
   several paths; add it as a separate, tested change, not in a speed patch.
6. **z-loss / logit softcap / label smoothing** are stability tools, not
   default quality boosts. Current CE has no label smoothing; keep it that
   way unless instability appears.
7. **Decoding settings matter as much as loss at 100M.** Deterministic/low
   temperature for maths, code and tool calls; moderate temperature for chat;
   repetition penalty is already on. The greedy fix above closes a real gap.

## 5. What still needs GPU verification

- Speed probe before/after these changes on Kaggle T4 x2 (tokens/s, ms/step).
- `TORCH_LOGS=recompiles` to confirm the length grid keeps compile graphs
  bounded; check `Compiled` vs eager fallback in logs.
- 2-rank DDP smoke run with `find_unused_parameters=False` (local CPU check
  only verifies every parameter receives a gradient).
- SDPA backend choice and peak VRAM at batch 16, length 384.
- Eval per-category accuracy and wrong-item list from the real 100M model.
- Kaggle training start still needs an explicit user "yes".

## 6. Sources

- PyTorch performance tuning: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
- torch.compile modes and dynamic shapes: https://docs.pytorch.org/docs/stable/generated/torch.compile.html
- SDPA / Flash constraints: https://pytorch.org/blog/accelerated-pytorch-2/
- DDP `no_sync` / unused params: https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
- SmolLM / SmolLM2 data-centric small-model training:
  https://huggingface.co/blog/smollm and https://arxiv.org/html/2502.02737
- DataComp-LM dedup/filtering: https://proceedings.neurips.cc/paper_files/paper/2024/file/19e4ea30dded58259665db375885e412-Paper-Datasets_and_Benchmarks_Track.pdf
- Quality Matters: synthetic tool data: https://aclanthology.org/2024.emnlp-main.285.pdf
- Sequence packing with FlashAttention: https://huggingface.co/blog/packing-with-FA2
- Small batch vs gradient accumulation: https://proceedings.neurips.cc/paper_files/paper/2025/file/dabfbf500318462382aa70a95466ad85-Paper-Conference.pdf
- Checkpoint averaging (LAWA, 125M): https://arxiv.org/html/2306.03241
- WSD schedules: https://proceedings.iclr.cc/paper_files/paper/2025/file/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Paper-Conference.pdf
- Muon efficiency: https://arxiv.org/html/2505.02222 and NorMuon: https://arxiv.org/html/2510.05491
- Small-model QK-norm / architecture ablations: https://arxiv.org/html/2602.02522 and https://arxiv.org/html/2309.14322
- Decoding methods: https://aclanthology.org/2024.emnlp-main.489.pdf
- Gemma 2 soft-cap / stability: https://huggingface.co/blog/gemma2 and https://arxiv.org/html/2410.16682
