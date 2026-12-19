# 2B Scale Readiness Plan

Current target is the 100M model only. This file records what is already done
for a future 2B run and what must come next.

## Already done (100M work that also helps 2B)

- Chat + tool markers (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`,
  `<|tool_start|>`, `<|tool_end|>`) are atomic tokenizer tokens. Token text
  leaks are gone before scaling.
- PMB readout uses real content tokens (not BOS) and chat writes happen once
  per finished turn without special tokens.
- Halting head trains via `adl_train_every=4` (single-loop path gives the
  ponder prior; every Nth optimizer step runs full ADL with the CE signal).
- GQA is in the architecture; GLT gives O(1) state memory for long context.
- Dataset v4 mix, dedupe, leak-free group-aware split, fixed eval set, and the
  data -> train -> eval -> data loop are in place.

## Before 2B

1. Train a 16K-32K BPE tokenizer (4K is right for 100M; 2B needs a bigger
   vocabulary). Reuse `ContinuumTokenizer` with the new vocab size and call
   `.add_chat_tokens()`; then train a fresh model with that vocab size.
2. Scale ladder with the same recipe and eval set: 100M -> 300M -> 800M -> 2B.
   Check the 120-item eval at every step.
3. Data: 2B needs roughly 40B+ tokens. The 300K v4 conversations are the 100M
   stage; plan for open web/code/maths corpora at 1000x scale with the same
   cleaning and dedupe rules.
4. Training runtime: DDP is enough for 100M. 2B needs FSDP/ZeRO-3 plus gradient
   checkpointing. 2B BF16 is ~4 GB weights and ~25-40 GB with optimizer state;
   2xT4 (16 GB each) is tight even with offload. Prefer an A100 80GB or rented
   GPU for the 2B step.
5. Optional after dense 2B works: sparse FFN / MoE. Start dense.
