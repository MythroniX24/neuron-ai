"""
Continuum SLM — Full Model Assembly with Adaptive Depth Looping.

Implements Sections 8, 9, and 16 of the architecture:
- Three-stage macro-structure: Perception → Reasoning Core (looped) → Output
- Adaptive Depth Looping (ADL) with halting head and variable per-token compute
- State management for GLT layers and window caches for Anchor Attention
"""

import functools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from continuum.model.layers import (
    FactorizedEmbedding, GLTLayer, GatedShardFFN, RMSNorm
)
from continuum.model.attention import AnchorAttention, PersistentMemoryBank

# Vision modules (core part of the architecture since Section 23)
from continuum.model.vision import (
    ContinuumVisionConfig, ContinuumVisionEncoder,
    create_vision_encoder_max, create_vision_encoder_small,
    create_vision_encoder_nano,
)


# ============================================================================
# Model Configuration
# ============================================================================

class ContinuumConfig:
    """Configuration for Continuum SLM, matching Section 17 tier table."""

    def __init__(
        self,
        # Model dimensions
        d_model: int = 192,
        d_state: int = 48,
        d_embed: int = 48,
        vocab_size: int = 8000,

        # Vision configuration (optional)
        vision_config: Optional[ContinuumVisionConfig] = None,

        # Layer counts and split
        n_layers: int = 6,
        glt_layers: int = 4,
        anchor_layers: int = 2,
        perception_layers: int = 2,
        core_layers: int = 2,
        output_layers: int = 2,

        # FFN
        ffn_expansion: int = 3,
        ffn_shards: int = 2,

        # Anchor Attention
        n_heads: int = 4,
        n_kv_heads: int = 2,
        window_size: int = 48,
        n_anchors: int = 8,
        n_static_anchors: int = 4,

        # Adaptive Depth Looping
        n_max_loops: int = 3,
        halt_threshold: float = 0.95,

        # Persistent Memory Bank
        pmb_slots: int = 16,
        pmb_readout: int = 4,
        chunk_size: int = 64,

        # Regularization
        dropout: float = 0.0,
        # Attention stability
        qk_norm: bool = True,
        # Tokenizer
        eos_token_id: int = 2,
    ):
        self.d_model = d_model
        self.d_state = d_state
        self.d_embed = d_embed
        self.vocab_size = vocab_size

        self.n_layers = n_layers
        self.glt_layers = glt_layers
        self.anchor_layers = anchor_layers
        self.perception_layers = perception_layers
        self.core_layers = core_layers
        self.output_layers = output_layers

        self.ffn_expansion = ffn_expansion
        self.ffn_shards = ffn_shards

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.window_size = window_size
        self.n_anchors = n_anchors
        self.n_static_anchors = n_static_anchors

        self.n_max_loops = n_max_loops
        self.halt_threshold = halt_threshold

        self.pmb_slots = pmb_slots
        self.pmb_readout = pmb_readout
        self.chunk_size = chunk_size

        self.dropout = dropout
        self.qk_norm = qk_norm
        self.eos_token_id = eos_token_id

        # Vision (optional)
        self.vision_config = vision_config
        self.has_vision = vision_config is not None

        # Validate
        assert perception_layers + core_layers + output_layers == n_layers
        assert glt_layers + anchor_layers == n_layers
        assert n_anchors - n_static_anchors == pmb_readout


# ============================================================================
# Mixer + FFN Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    A single transformer-style block: Mixer (GLT or Anchor) + Gated Shard FFN.
    Each with pre-norm and residual connection.
    """

    def __init__(self, mixer: nn.Module, ffn: GatedShardFFN):
        super().__init__()
        self.mixer = mixer
        self.ffn = ffn
        self.is_glt = isinstance(mixer, GLTLayer)
        self.is_anchor = isinstance(mixer, AnchorAttention)

    def forward_glt(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for GLT-based block."""
        o, state = self.mixer(x, state)  # GLT returns (output, new_state)
        o = self.ffn(o)
        return o, state

    def forward_anchor(
        self,
        x: torch.Tensor,
        window_k: torch.Tensor,
        window_v: torch.Tensor,
        pmb_readouts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Anchor Attention-based block.
        Returns (output, block_input) where block_input is the pre-mixer
        hidden state (needed for correct window cache updates).
        """
        block_input = x  # Save for window cache update
        o = self.mixer(x, window_k, window_v, pmb_readouts, causal_mask=False)
        o = self.ffn(o)
        return o, block_input


# ============================================================================
# Halting Head for Adaptive Depth Looping (Section 9)
# ============================================================================

class HaltingHead(nn.Module):
    """
    Tiny network that decides whether to continue looping the Reasoning Core.

    Reads the pooled hidden state after one core pass and outputs a halting
    probability p_i. Looping continues until cumulative p exceeds threshold
    or N_max is reached.

    Args:
        d_model: Hidden state dimension
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.pool_proj = nn.Linear(d_model, d_model // 4, bias=False)
        self.halt_proj = nn.Linear(d_model // 4, 1, bias=True)

        nn.init.normal_(self.pool_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.halt_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.halt_proj.bias, 1.0)  # Start biased toward halting

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden: [B, d_model] — pooled hidden state after core pass

        Returns:
            p: [B, 1] — halting probability in (0, 1)
        """
        # Mean pool if sequence provided
        if hidden.dim() == 3:
            hidden = hidden.mean(dim=1)

        pooled = F.silu(self.pool_proj(hidden))
        p = torch.sigmoid(self.halt_proj(pooled))
        return p


# ============================================================================
# Continuum Model
# ============================================================================

class ContinuumModel(nn.Module):
    """
    Complete Continuum SLM with three-stage architecture.

    Stages:
    1. Perception: Fixed-depth, fast. Converts token embeddings to representations.
    2. Reasoning Core: Shared-weight, looped 1..N_max times via ADL.
    3. Output: Fixed-depth. Converts representations to logits.

    State management:
    - Each GLT layer maintains a [d_state x d_state] recurrent state
    - Each Anchor Attention layer maintains a window K/V cache
    - PMB is shared across the entire network
    """

    def __init__(self, config: ContinuumConfig):
        super().__init__()
        self.config = config

        # ---- Embedding ----
        self.embedding = FactorizedEmbedding(
            config.vocab_size, config.d_model, config.d_embed
        )

        # ---- Build stages ----
        # ⚡ FIX: GLT/Anchor placement counters accumulate across ALL stages.
        # _build_stage() used to recount from its own (always-empty) stage
        # list, so every stage restarted from zero: intervals were evaluated
        # at the wrong absolute positions, the Reasoning Core (interval 2)
        # could never contain an anchor layer, and the small/medium tiers
        # silently violated their glt_layers/anchor_layers count contract.
        # The C++ port always derived positions from the ENTIRE model (as the
        # docstring below promises) — this aligns Python with it.
        self._glt_built = 0
        self._anchor_built = 0
        # FIX (T4 OOM): GLT scan gradient-checkpoint override. Auto-enabled by
        # shape inside _run_stage_parallel when the retained scan graph would
        # crowd the GPU; tests force it directly. Default off = unchanged path.
        self._ckpt_scan = False
        # ⚡ SPEED: chunk length for the exact einsum GLT scan in training.
        # The scan keeps [B, C, C, D] intermediates instead of [B, L, L, D],
        # so 128 costs 3x less compute and VRAM at seq 384. The recurrence is
        # linear, so passing the state from chunk to chunk is exact.
        # torch.profiler on Kaggle T4 showed cumprod_backward plus the
        # [B, L, L, D] elementwise muls at ~85% of a training step. Their cost
        # scales with the chunk length, so 32 is ~4x less of that work than
        # 128 at every curriculum length. The carry is fp32, so the values
        # move by fp32 rounding only (measured drift 1.2e-4 vs 9e-5 at 128).
        self._glt_einsum_chunk = 32

        # Stage 1: Perception (anchor_interval=3)
        self.perception_blocks = nn.ModuleList()
        self._build_stage(config.perception_layers, self.perception_blocks, is_perception_or_output=True)

        # Stage 2: Reasoning Core — shared weights, looped (anchor_interval=2)
        self.core_blocks = nn.ModuleList()
        self._build_stage(config.core_layers, self.core_blocks, is_perception_or_output=False)

        # Stage 3: Output (anchor_interval=3)
        self.output_blocks = nn.ModuleList()
        self._build_stage(config.output_layers, self.output_blocks, is_perception_or_output=True)

        # ---- Halting Head ----
        self.halting_head = HaltingHead(config.d_model)

        # ---- Persistent Memory Bank (shared) ----
        self.pmb = PersistentMemoryBank(
            n_slots=config.pmb_slots,
            d_mem=config.d_model,
            n_readout=config.pmb_readout,
        )

        # ---- Final norm ----
        self.final_norm = RMSNorm(config.d_model)
        # Non-persistent runtime zero used by the DDP zero-gradient anchor.
        # A buffer (not a literal 0.0) keeps the multiply in the compiled graph,
        # so backward still returns a zero grad tensor for the halting/PMB-write
        # parameters instead of dropping the edge. Not saved in state_dict.
        self.register_buffer("_zero_ponder_bias", torch.zeros(()), persistent=False)

        # ---- Vision Encoder (optional) ----
        self.vision_encoder = None
        if config.has_vision and config.vision_config is not None:
            self.vision_encoder = ContinuumVisionEncoder(
                config.vision_config, config.d_model
            )

        # ---- Count parameters ----
        self._n_params = sum(p.numel() for p in self.parameters())

    def _build_stage(self, n_layers: int, block_list: nn.ModuleList,
                      is_perception_or_output: bool = True):
        """
        Build a stage with interleaved GLT and Anchor Attention layers,
        each followed by a Gated Shard FFN.

        Interleaving pattern (Section 8):
        - Perception/Output: GLT-heavy (anchor_interval=3, i.e. fewer anchors)
        - Reasoning Core: Anchor every 2nd-3rd layer

        The layer type is chosen to match the global config counts.
        Anchors are placed at positions that fit the interleaving pattern
        across the ENTIRE model, not per-stage.

        Args:
            n_layers: Number of layers in this stage
            block_list: ModuleList to append blocks to
            is_perception_or_output: If True, use anchor_interval=3;
                                     if False (Core), use anchor_interval=2
        """
        config = self.config
        anchor_interval = 3 if is_perception_or_output else 2

        # Absolute index of this stage's FIRST block within the whole model
        # (the interval pattern is evaluated against the global layer
        # position, exactly like the C++ port's abs_l = stage_start + l).
        stage_abs_base = self._glt_built + self._anchor_built

        for i in range(n_layers):
            abs_idx = stage_abs_base + i

            # Decide layer type based on simple interleaving:
            # Anchor if: still need more anchors AND
            #   (GLT budget exhausted, OR interval matches, OR this is the last layer overall and we still have anchors left)
            use_anchor = False
            if self._anchor_built < config.anchor_layers:
                if self._glt_built >= config.glt_layers:
                    use_anchor = True
                elif (abs_idx + 1) % anchor_interval == 0:
                    use_anchor = True
                elif abs_idx == config.n_layers - 1 and self._anchor_built + 1 <= config.anchor_layers:
                    use_anchor = True

            if use_anchor:
                mixer = AnchorAttention(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    window_size=config.window_size,
                    n_anchors=config.n_anchors,
                    n_static_anchors=config.n_static_anchors,
                    dropout=config.dropout,
                    qk_norm=getattr(config, "qk_norm", True),
                )
                self._anchor_built += 1
            else:
                mixer = GLTLayer(
                    d_model=config.d_model,
                    d_state=config.d_state,
                    dropout=config.dropout,
                )
                self._glt_built += 1

            ffn = GatedShardFFN(
                d_model=config.d_model,
                expansion=config.ffn_expansion,
                num_shards=config.ffn_shards,
                dropout=config.dropout,
            )

            block_list.append(TransformerBlock(mixer, ffn))

    def _run_stage_perception(
        self,
        x: torch.Tensor,
        glt_states: List[Optional[torch.Tensor]],
        window_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        pmb_readouts: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run Perception stage: fixed single pass."""
        state_idx = 0
        window_idx = 0

        # ⚡ FIX: glt_states is indexed by BLOCK POSITION (init_states() appends
        # a state per GLT block and None per anchor block), so state_idx must
        # advance on EVERY block — not just GLT ones. The old GLT-only counting
        # shifted every GLT layer after an anchor onto the anchor's None slot
        # (and in ADL mode the restore then wiped the core's recurrent memory
        # every token).
        for block in self.perception_blocks:
            if block.is_glt:
                x, new_state = block.forward_glt(x, glt_states[state_idx])
                glt_states[state_idx] = new_state
                state_idx += 1
            else:
                wk, wv = window_caches[window_idx]
                # ⚡ FIX (train/inference mismatch): slide the window FIRST so the
                # current token sees ITSELF plus the previous w-1 tokens. Before,
                # the cache was updated AFTER attention, so decode attended only
                # to past tokens while teacher-forced training (parallel path)
                # allowed self-attention — the model was trained and run on two
                # different attention patterns.
                wk, wv = block.mixer.update_window_cache(x, wk, wv)
                x, _ = block.forward_anchor(x, wk, wv, pmb_readouts)
                window_caches[window_idx] = (wk, wv)
                window_idx += 1
                state_idx += 1  # ⚡ anchor blocks still occupy a glt_states slot (None)

        return x, glt_states, window_caches

    def _run_stage_core(
        self,
        x: torch.Tensor,
        glt_states: List[Optional[torch.Tensor]],
        window_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        pmb_readouts: Optional[torch.Tensor],
        token_idx: int = 0,
        max_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]], int, torch.Tensor]:
        """
        Run Reasoning Core with Adaptive Depth Looping.

        Loops the core blocks 1..N_max times. After each loop, the halting
        head decides whether to continue.

        Args:
            max_loops: If provided, overrides config.n_max_loops.
                       Use max_loops=1 during training for faster single-pass.

        Returns:
            x: Refined hidden state
            glt_states, window_caches: Updated
            n_loops: Number of iterations actually used
            ponder_cost: Ponder cost for training (0 if not training)
        """
        config = self.config
        n_loops_max = max_loops if max_loops is not None else config.n_max_loops
        entry_states = []
        halting_probs = []

        # Starting indices for core's portion of state/cache lists
        # glt_states list indexes ALL layers (including Anchor=Nones), so
        # state_idx starts at the total number of perception layers (not just GLT)
        state_idx = len(self.perception_blocks)
        window_idx = sum(1 for b in self.perception_blocks if b.is_anchor)

        # ⚡ TRAINING FAST PATH: when n_loops_max <= 1, skip all ADL overhead
        if n_loops_max <= 1:
            # Single pass through core blocks (no halting, no ACT, no ponder)
            # ⚡ FIX: state_idx advances on anchor blocks too (block-position
            # indexing — see _run_stage_perception).
            for block in self.core_blocks:
                if block.is_glt:
                    x, new_state = block.forward_glt(x, glt_states[state_idx])
                    glt_states[state_idx] = new_state
                    state_idx += 1
                else:
                    wk, wv = window_caches[window_idx]
                    # Slide first: match the parallel (training) path, where the
                    # current token is part of its own attention window.
                    wk, wv = block.mixer.update_window_cache(x, wk, wv)
                    x, _ = block.forward_anchor(x, wk, wv, pmb_readouts)
                    window_caches[window_idx] = (wk, wv)
                    window_idx += 1
                    state_idx += 1  # ⚡ anchor blocks still occupy a glt_states slot (None)
            n_loops = 1
            if self.training:
                # ⚡ FIX: give the halting head a gradient even on the 1-loop
                # fast path. Previously ponder_cost was a constant 0.0 here,
                # so the halting head received NO gradient during training
                # while inference still consulted it — ADL shipped untrained.
                # The ponder cost penalizes CONTINUING: for a single pass the
                # expected extra loops ≈ (1 - p), so the head is pushed toward
                # p → 1 ("halt after one pass"). Full-ADL training steps (see
                # ContinuumTrainer.adl_train_every) then provide the CE
                # counter-pressure when looping genuinely reduces loss.
                p1 = self.halting_head(x)  # [B, 1]
                ponder_cost = 0.01 * (1.0 - p1).mean()
            else:
                ponder_cost = torch.tensor(0.0, device=x.device)
            return x, glt_states, window_caches, n_loops, ponder_cost

        # Full ADL path (inference) — looping with halting
        #
        # ⚡ FIX: Snapshot the core anchor window caches BEFORE looping. Previously
        # every loop iteration appended the SAME token into each core anchor's
        # window cache, duplicating it up to N_max times per generated token.
        # Caches are now frozen during looping; after halting we apply exactly
        # ONE update per anchor layer using the final iteration's block inputs.
        n_core_anchors = sum(1 for b in self.core_blocks if b.is_anchor)
        core_window_start = sum(1 for b in self.perception_blocks if b.is_anchor)
        saved_core_caches = [
            tuple(t.clone() for t in window_caches[core_window_start + i])
            for i in range(n_core_anchors)
        ]
        last_anchor_inputs = {}

        # ⚡ FIX: persist the core GLT states as of the FIRST pass. Training
        # runs the core exactly once per token, so the recurrent memory stream
        # must advance exactly once per token at inference too — previously N
        # loops fast-forwarded the GLT state N times and every subsequent
        # token conditioned on a state the model had never been trained on.
        # The loop itself still uses the evolving states for its iterative
        # computation; only what we CARRY FORWARD is rolled back.
        core_state_slice = range(len(self.perception_blocks),
                                 len(self.perception_blocks) + len(self.core_blocks))
        first_pass_states = None

        for loop in range(n_loops_max):
            # Run core blocks (window caches intentionally NOT mutated here)
            # ⚡ FIX: state_idx advances on anchor blocks too (block-position
            # indexing — see _run_stage_perception).
            anchor_j = 0
            for j, block in enumerate(self.core_blocks):
                if block.is_glt:
                    x, new_state = block.forward_glt(x, glt_states[state_idx])
                    glt_states[state_idx] = new_state
                    state_idx += 1
                else:
                    wk, wv = window_caches[core_window_start + anchor_j]
                    x, block_input = block.forward_anchor(x, wk, wv, pmb_readouts)
                    last_anchor_inputs[anchor_j] = block_input
                    anchor_j += 1
                    state_idx += 1  # ⚡ anchor blocks still occupy a glt_states slot (None)

            if loop == 0:
                first_pass_states = [
                    glt_states[i].clone() if glt_states[i] is not None else None
                    for i in core_state_slice
                ]

            # Reset indices for next loop
            state_idx = len(self.perception_blocks)
            window_idx = sum(1 for b in self.perception_blocks if b.is_anchor)

            # Halting decision
            p = self.halting_head(x)  # [B, 1]
            halting_probs.append(p)
            entry_states.append(x)

            # Check if all batch items want to halt
            # ⚡ Phase 7: Direct tensor comparison (no .item()) — torch.compile friendly, no graph break
            cumulative_p = torch.stack(halting_probs, dim=0).sum(dim=0)  # [B, 1]
            if cumulative_p.min() >= config.halt_threshold:
                break

        # ⚡ FIX (ADL): exactly ONE window-cache update per core anchor layer,
        # based on pre-loop caches + the final loop iteration's inputs.
        core_anchor_mixers = [b.mixer for b in self.core_blocks if b.is_anchor]
        for a_j, mixer in enumerate(core_anchor_mixers):
            bi = last_anchor_inputs.get(a_j)
            wk_saved, wv_saved = saved_core_caches[a_j]
            if bi is not None:
                wk_new, wv_new = mixer.update_window_cache(bi, wk_saved, wv_saved)
            else:
                wk_new, wv_new = wk_saved, wv_saved
            window_caches[core_window_start + a_j] = (wk_new, wv_new)

        # ⚡ FIX (ADL): restore first-pass GLT states — exactly one recurrent
        # state advance per generated token, matching the training dynamics.
        if first_pass_states is not None:
            for offset, i in enumerate(core_state_slice):
                glt_states[i] = first_pass_states[offset]

        # ACT-style weighted combination
        n_loops = len(halting_probs)
        if n_loops > 1:
            probs = torch.stack(halting_probs, dim=0)
            cumulative = probs.cumsum(dim=0)
            # Correct ACT remainder: last prob absorbs remaining probability mass
            remainder = 1.0 - cumulative[-2].clamp(min=0, max=1.0)
            probs_normalized = probs.clone()
            probs_normalized[-1] = remainder

            x_combined = torch.zeros_like(x)
            total_weight = torch.zeros_like(probs_normalized[0])
            for state_i, prob_i in zip(entry_states, probs_normalized):
                x_combined = x_combined + prob_i * state_i
                total_weight = total_weight + prob_i
            # ⚡ FIX: guard against vanishing weight mass (halting head pushed
            # toward 0) — average the entries instead of exploding through a
            # 1e-8 division.
            if torch.all(total_weight < 1e-4):
                x = torch.stack(entry_states, dim=0).mean(dim=0)
            else:
                x = x_combined / total_weight.clamp(min=1e-8)

            if self.training:
                # ⚡ FIX: the ponder cost must penalize LOOPING (expected extra
                # compute). It previously summed the halting probabilities —
                # which REWARDS never halting, the exact opposite of the
                # intended ACT pressure.
                ponder_cost = 0.01 * sum((1.0 - p).mean() for p in halting_probs)
            else:
                ponder_cost = torch.tensor(0.0, device=x.device)
        else:
            ponder_cost = torch.tensor(0.0, device=x.device)

        return x, glt_states, window_caches, n_loops, ponder_cost

    def _run_stage_output(
        self,
        x: torch.Tensor,
        glt_states: List[Optional[torch.Tensor]],
        window_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        pmb_readouts: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run Output stage: fixed single pass."""
        state_idx = len(self.perception_blocks) + len(self.core_blocks)
        window_idx = sum(1 for b in self.perception_blocks if b.is_anchor) + \
                     sum(1 for b in self.core_blocks if b.is_anchor)

        # ⚡ FIX: state_idx advances on anchor blocks too (block-position
        # indexing — see _run_stage_perception).
        for block in self.output_blocks:
            if block.is_glt:
                x, new_state = block.forward_glt(x, glt_states[state_idx])
                glt_states[state_idx] = new_state
                state_idx += 1
            else:
                wk, wv = window_caches[window_idx]
                # Slide first (see _run_stage_perception) so decode's causal
                # pattern matches teacher-forced training exactly.
                wk, wv = block.mixer.update_window_cache(x, wk, wv)
                x, _ = block.forward_anchor(x, wk, wv, pmb_readouts)
                window_caches[window_idx] = (wk, wv)
                window_idx += 1
                state_idx += 1  # ⚡ anchor blocks still occupy a glt_states slot (None)

        return x, glt_states, window_caches

    def init_states(self, batch_size: int = 1, device: str = "cpu",
                    dtype: torch.dtype = torch.float32) -> Tuple[
        List[Optional[torch.Tensor]],
        List[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """Initialize fresh GLT states and window caches."""
        glt_states = []
        window_caches = []

        for block in (list(self.perception_blocks) +
                      list(self.core_blocks) +
                      list(self.output_blocks)):
            if block.is_glt:
                glt_states.append(
                    block.mixer.reset_state(batch_size, device, dtype)
                )
            else:
                glt_states.append(None)  # Placeholder for anchor layers
                window_caches.append(
                    block.mixer.init_window_cache(batch_size, device, dtype)
                )

        return glt_states, window_caches

    def _glt_scan_branch(self, block, x_norm):
        """Run one GLT block's mixer: gates + parallel scan + readout.

        Extracted from _run_stage_parallel so the WHOLE computation can be
        gradient-checkpointed as one unit - the scan's [B, L, D, D] round
        buffers dominate training VRAM. Deterministic (no dropout / RNG
        inside): safe to recompute during backward.
        """
        mixer = block.mixer
        k = mixer.W_k(x_norm)      # [B, L, d_state]
        v = mixer.W_v(x_norm)
        q = mixer.W_q(x_norm)
        k = mixer.kv_norm(k)
        v = mixer.kv_norm(v)
        gamma = torch.sigmoid(mixer.W_gamma(x_norm))
        iota = torch.sigmoid(mixer.W_iota(x_norm))
        r_gate = torch.sigmoid(mixer.W_r(x_norm))

        # Lazy import to avoid circular dependency with the training module
        from continuum.training.parallel_scan import glt_parallel_forward_with_state

        # ⚡ Quantized layers (INT8 inference) store weight_int8 + scale and
        # expose a dequantized `weight` property. Cast to the activation dtype
        # so the scan stays FP16/BF16 under AMP instead of promoting to FP32.
        w_o = mixer.W_o.weight
        if w_o.dtype != x_norm.dtype:
            w_o = w_o.to(x_norm.dtype)

        o, final_state = glt_parallel_forward_with_state(
            k, v, q, gamma, iota, r_gate, w_o,
            chunk_size=None,
            # ⚡ SPEED: the exact einsum scan runs in 128-token chunks. The
            # recurrence is linear, so carrying the final state from chunk to
            # chunk gives the same values as one long scan, while the
            # [B, L, L, D] intermediates shrink 3x at seq 384. That cuts the
            # scan's compute 3x and its VRAM 3x — no quality change.
            einsum_chunk=self._glt_einsum_chunk,
        )  # o: [B, L, d_model], final_state: [B, D, D]
        return o, final_state

    def _run_stage_parallel(
        self,
        x: torch.Tensor,
        block_list: torch.nn.ModuleList,
        glt_states: List[Optional[torch.Tensor]],
        window_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        pmb_readouts: Optional[torch.Tensor],
        state_offset: int = 0,
        window_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Phase 2: Process ALL tokens through a stage in PARALLEL.
        
        Uses parallel scan for GLT layers (O(log n) vs O(n) sequential)
        and batched attention for Anchor layers (single matmul vs per-token matmuls).
        
        Args:
            x: [B, seq_len, d_model] input for all tokens
            block_list: List of TransformerBlock for this stage
            glt_states: Full state list (indexed by state_offset)
            window_caches: Full window cache list (indexed by window_offset)
            pmb_readouts: PMB readout vectors
            state_offset: Starting index in glt_states for this stage
            window_offset: Starting index in window_caches for this stage
        
        Returns:
            x: [B, seq_len, d_model] output for all tokens
            glt_states, window_caches: Updated
        """
        state_idx = state_offset
        window_idx = window_offset

        # ⚡ FIX: state_idx must track BLOCK POSITION (init_states() indexes
        # glt_states by block position, with None at anchor slots) — advance it
        # on anchor blocks too, not just GLT ones.
        for block in block_list:
            if block.is_glt:
                # ---- GLT: Parallel scan (O(log n)) ----
                residual = x
                x_norm = block.mixer.norm(x)  # [B, L, d_model]
                D = block.mixer.d_state
                B, L, _ = x_norm.shape

                # The O(L^2) einsum scan retains ~3 broadcast [B,L,L,D]
                # readout tensors per layer — far smaller than the old
                # [B,L,D,D] scan graph. Checkpointing is now only a safety
                # net for extreme shapes.
                # ⚡ SPEED: the scan runs in chunks (self._glt_einsum_chunk),
                # so the retained tensors are [B, C, C, D], not [B, L, L, D].
                # At seq 384 that is 3x less live memory, which also means the
                # checkpoint branch below almost never fires (no recompute).
                _chunk = min(L, max(1, self._glt_einsum_chunk))
                _est_bytes = (3.0 * B * _chunk * _chunk * D
                              * (2 if x_norm.dtype == torch.float16 else 4)
                              * self.config.glt_layers)
                _use_ckpt = bool(
                    self._ckpt_scan
                    or (x.is_cuda and self.training and _est_bytes > 11.0e9)
                )
                if _use_ckpt:
                    # NOTE: use functools.partial, NOT a lambda over `block` —
                    # checkpoint re-runs this in backward, AFTER the loop
                    # finished; a lambda would late-bind the loop variable to
                    # the LAST block (an anchor) and crash with AttributeError.
                    o, final_state = torch.utils.checkpoint.checkpoint(
                        functools.partial(self._glt_scan_branch, block),
                        x_norm,
                        use_reentrant=False,
                    )
                else:
                    o, final_state = self._glt_scan_branch(block, x_norm)

                # FIX: apply the mixer's dropout like the sequential path
                # does (on the branch, before the residual add) - it was
                # silently skipped in the parallel training path, making the
                # config's dropout a no-op for GLT mixers. Kept OUTSIDE the
                # checkpointed region so recompute never re-rolls RNG.
                if block.mixer.dropout.p > 0:
                    o = block.mixer.dropout(o)
                x = residual + o
                x = block.ffn(x)

                glt_states[state_idx] = final_state
                state_idx += 1
            
            else:
                # ---- Anchor: Batched attention ----
                # ⚡ FIX: Attend over [anchors | CURRENT CHUNK K/V] with an exact
                # causal mask. Previously this attended over the PREVIOUS stage's
                # stale window cache (the last-ws tokens of the same sequence),
                # which leaked future tokens into early positions and misaligned
                # the causal mask whenever L != window_size. Using the current
                # chunk as keys with slot-aligned causal masking matches standard
                # teacher-forced attention and the sequential decode semantics.
                B, L, _ = x.shape
                n_kv = block.mixer.n_kv_heads
                hd = block.mixer.head_dim
                ws = block.mixer.window_size

                x_norm_full = block.mixer.norm(x)  # [B, L, d_model]
                # ⚡ SPEED: for a plain linear W_qkv, project only the K+V rows
                # directly (identical values to slicing the fused K/V weight,
                # without building the concatenated buffer). Quantized layers
                # keep the fused dequantized path.
                if getattr(block.mixer, "_w_qkv_format", "linear") == "linear":
                    cur_k, cur_v = block.mixer._project_kv(x_norm_full)
                else:
                    kv_all = F.linear(x_norm_full, block.mixer._get_fused_kv_weight())  # [B, L, 2*kv_dim]
                    ck, cv = kv_all.split([block.mixer.kv_dim, block.mixer.kv_dim], dim=-1)
                    cur_k = ck.view(B, L, n_kv, hd)
                    cur_v = cv.view(B, L, n_kv, hd)

                # Attention over anchors + current chunk (causal within chunk).
                # NOTE: K/V are intentionally NOT left-padded here — the causal
                # mask assumes window slot j == sequence position j.
                o = block.mixer(x, cur_k, cur_v, pmb_readouts, causal_mask=True)
                o = block.ffn(o)

                # Update this layer's persistent window cache with the LAST ws tokens
                wk_new, wv_new = cur_k[:, -ws:, :, :], cur_v[:, -ws:, :, :]
                actual_ws = wk_new.shape[1]
                if actual_ws < ws:
                    pad = ws - actual_ws
                    pk = torch.zeros(B, pad, n_kv, hd, device=x.device, dtype=wk_new.dtype)
                    pv = torch.zeros(B, pad, n_kv, hd, device=x.device, dtype=wv_new.dtype)
                    wk_new = torch.cat([pk, wk_new], dim=1)
                    wv_new = torch.cat([pv, wv_new], dim=1)
                window_caches[window_idx] = (wk_new, wv_new)
                window_idx += 1
                state_idx += 1  # ⚡ anchor blocks still occupy a glt_states slot (None)

                x = o  # Anchor already includes residual
        
        return x, glt_states, window_caches


    def invalidate_weight_caches(self):
        """Clear every anchor mixer's cached K/V-derived tensors.

        Must run after an optimizer step that updates W_qkv in place without
        bumping its _version (fused AdamW on CUDA), or training keeps using the
        step-0 K/V projection while the saved/reloaded model uses the trained one.
        """
        for block in (list(self.perception_blocks) +
                      list(self.core_blocks) +
                      list(self.output_blocks)):
            mixer = getattr(block, "mixer", None)
            inv = getattr(mixer, "invalidate_weight_cache", None)
            if inv is not None:
                inv()

    def _get_pmb_readouts(self, x: torch.Tensor,
                          valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Fetch PMB readouts using the actual content tokens as query.

        ⚡ FIX (PMB readout): the old query was x[:, 0, :] — the BOS/embedding
        of the FIRST token. We pool the real content tokens (skip position 0).
        ⚡ QUALITY (padding): batches are padded to a rectangle, so the old
        mean included pad tokens and every padded batch read memory with a
        different query than the unpadded sample. `valid_mask` (input_ids != 0)
        now excludes pads from the mean. With no padding this is exactly the
        old mean, so inference and existing checkpoints keep the same math.
        """
        if x.dim() == 3:
            if x.shape[1] > 1:
                content = x[:, 1:, :]
                if valid_mask is not None and valid_mask.shape[1] >= x.shape[1]:
                    mask = valid_mask[:, 1:x.shape[1]].to(dtype=content.dtype)
                    counts = mask.sum(dim=1, keepdim=True)
                    pooled = (content * mask.unsqueeze(-1)).sum(dim=1) / counts.clamp_min(1.0)
                    query = torch.where(counts > 0, pooled, x[:, 0, :])
                else:
                    query = content.mean(dim=1)
            else:
                query = x[:, 0, :]
        else:
            query = x
        return self.pmb.read(query)

    def forward(
        self,
        token_ids: torch.Tensor,
        glt_states: Optional[List[Optional[torch.Tensor]]] = None,
        window_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        core_max_loops: Optional[int] = None,
        pmb_readouts: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass for one or more tokens.

        Args:
            token_ids: [B, seq_len] token IDs
            glt_states: List of GLT states (one per GLT layer), or None to init
            window_caches: List of (window_k, window_v) tuples (one per Anchor layer), or None
            core_max_loops: Max ADL loops for the Reasoning Core. None uses
                            config.n_max_loops; pass 1 to disable looping
                            (recommended for checkpoints trained without
                            full-ADL steps).

        Returns:
            Dict with:
                'logits': [B, seq_len, vocab_size] — next-token logits
                'glt_states': Updated GLT states
                'window_caches': Updated window caches
                'n_loops': Average number of core loops used (for monitoring)
                'ponder_cost': Ponder cost value (for training loss)
        """
        # ⚡ DDP training dispatch: DistributedDataParallel only splits and
        # synchronises the module's __call__. Training needs the parallel
        # forward, so when `_train_parallel` is set (by the DDP launcher) a
        # plain forward() call IS the parallel training forward. Without this,
        # DDP runs the sequential token loop and never syncs gradients.
        if (getattr(self, "_train_parallel", False) and self.training
                and glt_states is None and window_caches is None
                and token_ids.dim() == 2):
            # ⚡ SPEED: DDP training can attach a torch.compile'd copy of
            # forward_parallel here (with a permanent eager fallback). It
            # returns exactly the same tensors as forward_parallel.
            compiled = getattr(self, "_compiled_train_fwd", None)
            if compiled is not None and pmb_readouts is None:
                return compiled(token_ids, core_max_loops=core_max_loops)
            return self.forward_parallel(token_ids, core_max_loops=core_max_loops,
                                        pmb_readouts=pmb_readouts)

        B, seq_len = token_ids.shape
        device = token_ids.device
        dtype = self.embedding.embed_table.weight.dtype

        # ⚡ FIX: initialize whichever state list is missing instead of
        # silently discarding a provided one.
        if glt_states is None or window_caches is None:
            fresh_glt, fresh_windows = self.init_states(B, str(device), dtype)
            if glt_states is None:
                glt_states = fresh_glt
            if window_caches is None:
                window_caches = fresh_windows

        # Token → embeddings
        x = self.embedding.embed(token_ids)  # [B, seq_len, d_model]

        # ⚡ Phase 1: Precompute static anchor K/V once (identical for all tokens)
        for block in (list(self.perception_blocks) +
                      list(self.core_blocks) +
                      list(self.output_blocks)):
            if block.is_anchor:
                block.mixer.refresh_static_cache()

        # Fetch PMB readouts once per forward pass. Allow callers (e.g.
        # incremental generation) to reuse readouts computed on an earlier
        # chunk so the attention anchors stay identical to the training path,
        # which computes them once from the first token of the sequence.
        if pmb_readouts is None:
            pmb_readouts = self._get_pmb_readouts(x, valid_mask=(token_ids != 0))

        total_loops = 0
        total_ponder = torch.tensor(0.0, device=device)

        outputs = []
        for t in range(seq_len):
            xt = x[:, t, :]  # [B, d_model]

            # Stage 1: Perception
            xt, glt_states, window_caches = self._run_stage_perception(
                xt, glt_states, window_caches, pmb_readouts
            )

            # Stage 2: Reasoning Core (looped)
            xt, glt_states, window_caches, n_loops, ponder = self._run_stage_core(
                xt, glt_states, window_caches, pmb_readouts, token_idx=t,
                max_loops=core_max_loops,
            )
            total_loops += n_loops
            total_ponder = total_ponder + ponder

            # Stage 3: Output
            xt, glt_states, window_caches = self._run_stage_output(
                xt, glt_states, window_caches, pmb_readouts
            )

            outputs.append(xt)

        # Stack outputs
        x = torch.stack(outputs, dim=1)  # [B, seq_len, d_model]

        # Final norm + output projection
        x = self.final_norm(x)
        logits = self.embedding.project_to_logits(x)  # [B, seq_len, vocab_size]

        avg_loops = total_loops / max(seq_len, 1)

        return {
            "logits": logits,
            "glt_states": glt_states,
            "window_caches": window_caches,
            "n_loops": avg_loops,
            "ponder_cost": total_ponder / max(seq_len, 1) + self._fast_path_zero_anchor(),
            "pmb_readouts": pmb_readouts,
        }

    def _fast_path_zero_anchor(self) -> torch.Tensor:
        """Graph-connected exact zero for parameters unused on the fast path.

        ⚡ SPEED (DDP): the halting head is skipped on core_max_loops=1 steps
        and PMB.W_update is only used by the external memory write. DDP's
        find_unused_parameters=True graph walk cost time on every step.
        Multiplying their parameter sums by 0.0 gives them a zero gradient,
        so every parameter is 'used' and DDP can disable that walk. The loss
        value and all non-zero gradients are unchanged.
        """
        total = None
        for p in (self.pmb.write_scale,
                  *self.pmb.W_update.parameters(),
                  *self.halting_head.parameters()):
            total = p.sum() if total is None else total + p.sum()
        if total is None:
            total = self.final_norm.scale.sum()
        return total * self._zero_ponder_bias.to(device=total.device, dtype=total.dtype)

    def forward_parallel(
        self,
        token_ids: torch.Tensor,
        core_max_loops: Optional[int] = None,
        pmb_readouts: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Parallel forward pass (see _forward_from_embeddings)."""
        """
        Phase 2: Parallel forward — Perception & Output batched, Core per-token.
        
        Reduces Python overhead by 70-80% compared to token-by-token forward.
        Only the Core stage (with ADL halting) processes tokens sequentially.
        
        Delegates to _forward_from_embeddings to share logic with multimodal path.
        
        Args:
            token_ids: [B, seq_len] token IDs
            core_max_loops: Max ADL loops for Core stage. Use 1 for training.
                            None = use config.n_max_loops.
        
        Returns:
            Dict with logits, glt_states, window_caches, n_loops, ponder_cost
        """
        # Embed tokens, then delegate to shared embeddings→logits pipeline
        embeddings = self.embedding.embed(token_ids)
        return self._forward_from_embeddings(
            embeddings, core_max_loops=core_max_loops,
            pmb_readouts=pmb_readouts,
            valid_mask=(token_ids != 0),
        )


    def _forward_from_embeddings(
        self,
        embeddings: torch.Tensor,
        core_max_loops: Optional[int] = None,
        pmb_readouts: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Internal: Run stages starting from pre-computed embeddings.
        Used by forward_multimodal for vision+text fusion.

        Args:
            embeddings: [B, total_len, d_model] pre-computed embeddings
            core_max_loops: Max ADL loops for Core stage (1 for training)

        Returns:
            Dict with logits, glt_states, window_caches, n_loops, ponder_cost
        """
        B, seq_len, _ = embeddings.shape
        device = embeddings.device
        dtype = embeddings.dtype

        # Initialize states
        glt_states, window_caches = self.init_states(B, str(device), dtype)

        # Refresh static anchor caches for all layers
        for block in (list(self.perception_blocks) +
                      list(self.core_blocks) +
                      list(self.output_blocks)):
            if block.is_anchor:
                block.mixer.refresh_static_cache()

        # Get PMB readouts (reuse caller-provided ones for incremental passes)
        if pmb_readouts is None:
            pmb_readouts = self._get_pmb_readouts(embeddings, valid_mask=valid_mask)

        # === STAGE 1: Parallel Perception ===
        x, glt_states, window_caches = self._run_stage_parallel(
            embeddings, self.perception_blocks, glt_states, window_caches,
            pmb_readouts, state_offset=0, window_offset=0
        )

        # === STAGE 2: Core ===
        core_state_start = len(self.perception_blocks)
        core_window_start = sum(1 for b in self.perception_blocks if b.is_anchor)

        if core_max_loops is not None and core_max_loops <= 1:
            # Training fast path: fully parallel
            x, glt_states, window_caches = self._run_stage_parallel(
                x, self.core_blocks, glt_states, window_caches,
                pmb_readouts, state_offset=core_state_start,
                window_offset=core_window_start,
            )
            # One core pass per token; report it as 1.0 loop like the
            # sequential 1-loop path does (was reported as 0.0).
            total_loops = seq_len
            total_ponder = torch.tensor(0.0, device=device)
        else:
            total_loops = 0
            total_ponder = torch.tensor(0.0, device=device)
            core_outputs = []

            # ⚡ FIX: zero the core anchors' window caches before the per-token
            # loop. The parallel perception stage wrote the chunk's LAST ws
            # tokens into them — those are FUTURE positions relative to the
            # first tokens the core processes, so the core anchors leaked
            # future context into training (~first ws positions of every
            # sample). Fresh zero caches match the sequential forward()'s
            # cold-start semantics; the loop fills them token by token.
            _anchor_slot = core_window_start
            for _block in self.core_blocks:
                if _block.is_anchor:
                    window_caches[_anchor_slot] = _block.mixer.init_window_cache(
                        B, str(device), dtype
                    )
                    _anchor_slot += 1

            for t in range(seq_len):
                xt = x[:, t, :]
                xt, glt_states, window_caches, n_loops, ponder = self._run_stage_core(
                    xt, glt_states, window_caches, pmb_readouts,
                    token_idx=t, max_loops=core_max_loops,
                )
                total_loops += n_loops
                total_ponder = total_ponder + ponder
                core_outputs.append(xt)

            x = torch.stack(core_outputs, dim=1)

        # === STAGE 3: Parallel Output ===
        output_state_start = len(self.perception_blocks) + len(self.core_blocks)
        output_window_start = core_window_start + sum(1 for b in self.core_blocks if b.is_anchor)

        x, glt_states, window_caches = self._run_stage_parallel(
            x, self.output_blocks, glt_states, window_caches,
            pmb_readouts, state_offset=output_state_start, window_offset=output_window_start
        )

        # Final norm + output projection
        x = self.final_norm(x)
        logits = self.embedding.project_to_logits(x)

        avg_loops = total_loops / max(seq_len, 1)

        return {
            "logits": logits,
            "glt_states": glt_states,
            "window_caches": window_caches,
            "n_loops": avg_loops,
            "ponder_cost": total_ponder / max(seq_len, 1) + self._fast_path_zero_anchor(),
            "pmb_readouts": pmb_readouts,
        }

    def forward_multimodal(
        self,
        pixel_values: torch.Tensor,
        token_ids: torch.Tensor,
        core_max_loops: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Multimodal forward pass — vision + text.

        Encodes the image through the vision encoder, prepends vision tokens
        to text tokens, then processes everything through the model stages.

        Args:
            pixel_values: [B, C, H, W] normalized image
            token_ids: [B, seq_len] text token IDs
            core_max_loops: Max ADL loops for Core stage (1 for training)

        Returns:
            Dict with logits, glt_states, window_caches, n_loops, ponder_cost
        """
        if self.vision_encoder is None:
            raise RuntimeError(
                "Vision encoder not initialized. Create model with vision_config."
            )

        # 1. Encode vision → [B, N_patches, d_model]
        vision_tokens = self.vision_encoder(pixel_values)

        # 2. Embed text → [B, L_text, d_model]
        text_tokens = self.embedding.embed(token_ids)

        # 3. Concatenate: vision first, then text (LLaVA-style)
        all_embeddings = torch.cat([vision_tokens, text_tokens], dim=1)

        # 4. Process through stages starting from pre-computed embeddings
        return self._forward_from_embeddings(all_embeddings, core_max_loops=core_max_loops)

    def generate_multimodal(
        self,
        pixel_values: torch.Tensor,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Multimodal autoregressive generation — image + text prompt.

        Encodes the image once, prepends vision embeddings to text,
        processes the full vision+text prefix, then generates token-by-token.

        Args:
            pixel_values: [1, C, H, W] single image
            prompt_ids: [1, prompt_len] text prompt tokens
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold

        Returns:
            generated_ids: generated token IDs
            loop_counts: Per-token ADL loop counts
        """
        if self.vision_encoder is None:
            raise RuntimeError(
                "Vision encoder not initialized. Create model with vision_config."
            )

        self.eval()
        device = pixel_values.device
        B = pixel_values.shape[0]

        with torch.no_grad():
            # 1. Encode vision once
            vision_tokens = self.vision_encoder(pixel_values)  # [1, N, d_model]
            N_vision = vision_tokens.shape[1]

            # 2. Embed text
            text_embeddings = self.embedding.embed(prompt_ids)  # [1, L, d_model]

            # 3. Build full prefix embeddings: vision + text
            prefix_embeddings = torch.cat([vision_tokens, text_embeddings], dim=1)  # [1, N+L, d_model]

            # 4. Run forward on the full prefix to get initial state + logits
            # ⚡ FIX: generate at the SAME core depth training uses (1 loop).
            # None here ran the untrained ADL loop stack during multimodal chat.
            result = self._forward_from_embeddings(prefix_embeddings, core_max_loops=1)
            glt_states = result["glt_states"]
            window_caches = result["window_caches"]
            pmb_readouts = result.get("pmb_readouts")
            next_logits = result["logits"][:, -1, :]  # Last position logits

            # Track generated tokens
            generated = list(prompt_ids[0].tolist())
            loop_counts = []

            # 5. Generate token-by-token
            for _ in range(max_new_tokens):
                logits = next_logits / temperature

                if top_k > 0:
                    top_k_vals, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < top_k_vals[:, -1:]] = float("-inf")

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated.append(next_token[0, 0].item())

                if next_token[0, 0].item() == self.config.eos_token_id:
                    break

                # Forward the new token through the sequential path.
                # ⚡ core_max_loops=1: match the training core depth.
                result = self.forward(next_token, glt_states, window_caches,
                                      core_max_loops=1, pmb_readouts=pmb_readouts)
                glt_states = result["glt_states"]
                window_caches = result["window_caches"]
                pmb_readouts = result.get("pmb_readouts", pmb_readouts)
                next_logits = result["logits"][:, -1, :]
                loop_counts.append(result["n_loops"])

        return torch.tensor([generated], device=device), loop_counts

    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Autoregressive text generation.

        Args:
            prompt_ids: [1, prompt_len] token IDs
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold

        Returns:
            generated_ids: [1, prompt_len + new_tokens]
            loop_counts: Per-token ADL loop counts (for monitoring)
        """
        self.eval()
        device = prompt_ids.device
        B = prompt_ids.shape[0]
        # ⚡ FIX: generation only ever tracked/sampled batch item 0 (and
        # returned a [1, len] tensor even for B > 1) — fail loudly instead.
        if B != 1:
            raise ValueError(
                f"ContinuumModel.generate() supports batch size 1 only (got {B}); "
                "loop over the batch instead."
            )
        generated = list(prompt_ids[0].tolist())
        loop_counts = []

        # Initialize states
        glt_states, window_caches = self.init_states(
            B, str(device), self.embedding.embed_table.weight.dtype
        )

        # Prefill: process the prompt.
        # ⚡ core_max_loops=1: the model is trained with a single core pass
        # (the parallel training path). The old call passed no value, so the
        # prompt went through the FULL ADL loop with a halting head that
        # training never fitted — the reply then started from states the model
        # was never trained on.
        with torch.no_grad():
            result = self.forward(prompt_ids, glt_states, window_caches,
                                  core_max_loops=1)
            glt_states = result["glt_states"]
            window_caches = result["window_caches"]
            pmb_readouts = result.get("pmb_readouts")
            next_logits = result["logits"][:, -1, :]  # Last position logits

            # Generate new tokens
            for _ in range(max_new_tokens):
                # Apply temperature
                logits = next_logits / temperature

                # Top-k filtering
                if top_k > 0:
                    top_k_vals, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < top_k_vals[:, -1:]] = float("-inf")

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # ⚡ No clone needed — shift right directly, then set first col
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float("-inf")

                # Sample
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]

                generated.append(next_token[0, 0].item())

                # Check for EOS
                if next_token[0, 0].item() == self.config.eos_token_id:
                    break

                # Forward the new token
                result = self.forward(next_token, glt_states, window_caches,
                                      core_max_loops=1, pmb_readouts=pmb_readouts)
                glt_states = result["glt_states"]
                window_caches = result["window_caches"]
                pmb_readouts = result.get("pmb_readouts", pmb_readouts)
                next_logits = result["logits"][:, -1, :]
                loop_counts.append(result["n_loops"])

        return torch.tensor([generated], device=device), loop_counts

    def serialize_state(
        self,
        glt_states: List[Optional[torch.Tensor]],
        window_caches: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict:
        """
        Serialize runtime state for app lifecycle management (Section 13).
        Returns a small, fixed-size dict that can be saved/loaded.
        """
        state_dict = {
            "glt_states": [
                s.cpu().clone() if s is not None else None
                for s in glt_states
            ],
            "window_caches": [
                (wk.cpu().clone(), wv.cpu().clone())
                for wk, wv in window_caches
            ],
            "pmb_slots": self.pmb.serialize().cpu(),
        }
        return state_dict

    def deserialize_state(self, state_dict: Dict, device: str = "cpu") -> Tuple[
        List[Optional[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]
    ]:
        """Restore runtime state from serialized dict."""
        glt_states = [
            s.to(device) if s is not None else None
            for s in state_dict["glt_states"]
        ]
        window_caches = [
            (wk.to(device), wv.to(device))
            for wk, wv in state_dict["window_caches"]
        ]
        self.pmb.deserialize(state_dict["pmb_slots"].to(device))
        return glt_states, window_caches

    @property
    def num_params(self) -> int:
        return self._n_params


# ============================================================================
# Factory function for standard tiers (Section 17)
# ============================================================================

def create_continuum_nano(vocab_size: int = 8000, with_vision: bool = False) -> ContinuumModel:
    """
    Create Continuum-Nano: ~5M parameters (~7M with vision).

    Tier: Lightweight — runs on any CPU, ideal for speculative decoding drafts.
    Arch: 6 layers (4 GLT + 2 Anchor), d_model=192, 4 heads
    VRAM: ~50 MB (FP32), ~15 MB (INT8)

    Args:
        vocab_size: Vocabulary size (default 8000)
        with_vision: If True, include ViGLT vision encoder
    """
    vision_cfg = ContinuumVisionConfig(
        image_size=224, patch_size=16,
        d_vision=128, d_v_state=32,
        n_bi_glt_layers=2, n_anchor_layers=1,
        n_heads=4, n_kv_heads=2, spatial_window=25,
        ffn_expansion=2, ffn_shards=2,
    ) if with_vision else None
    return ContinuumModel(ContinuumConfig(
        d_model=192, d_state=48, d_embed=48, vocab_size=vocab_size,
        n_layers=6, glt_layers=4, anchor_layers=2,
        perception_layers=2, core_layers=2, output_layers=2,
        ffn_expansion=3, ffn_shards=2,
        n_heads=4, n_kv_heads=2, window_size=48,
        n_anchors=8, n_static_anchors=4,
        n_max_loops=3, halt_threshold=0.95,
        pmb_slots=16, pmb_readout=4, chunk_size=64,
        vision_config=vision_cfg,
    ))


def create_continuum_small(vocab_size: int = 12000, with_vision: bool = False) -> ContinuumModel:
    """
    Create Continuum-Small: ~20M parameters (~25M with vision).

    Tier: Medium — runs on phone with INT8, good for mobile deployment.
    Arch: 8 layers (5 GLT + 3 Anchor), d_model=384, 8 heads
    VRAM: ~200 MB (FP32), ~60 MB (INT8)
    """
    vision_cfg = ContinuumVisionConfig(
        image_size=224, patch_size=16,
        d_vision=192, d_v_state=64,
        n_bi_glt_layers=3, n_anchor_layers=1,
        n_heads=4, n_kv_heads=2, spatial_window=25,
        ffn_expansion=3, ffn_shards=2,
    ) if with_vision else None
    return ContinuumModel(ContinuumConfig(
        d_model=384, d_state=96, d_embed=80, vocab_size=vocab_size,
        n_layers=8, glt_layers=5, anchor_layers=3,
        perception_layers=3, core_layers=2, output_layers=3,
        ffn_expansion=4, ffn_shards=4,
        n_heads=8, n_kv_heads=4, window_size=96,
        n_anchors=12, n_static_anchors=4,
        n_max_loops=4, halt_threshold=0.95,
        pmb_slots=32, pmb_readout=8, chunk_size=64,
        vision_config=vision_cfg,
    ))


def create_continuum_medium(vocab_size: int = 16000, with_vision: bool = False) -> ContinuumModel:
    """
    Create Continuum-Medium: ~50M parameters (~60M with vision).

    Tier: Large — good quality/speed tradeoff, T4 GPU recommended.
    Arch: 10 layers (7 GLT + 3 Anchor), d_model=512, 8 heads
    VRAM: ~600 MB (FP32), ~150 MB (INT8)
    """
    vision_cfg = ContinuumVisionConfig(
        image_size=224, patch_size=16,
        d_vision=256, d_v_state=96,
        n_bi_glt_layers=4, n_anchor_layers=1,
        n_heads=6, n_kv_heads=3, spatial_window=36,
        ffn_expansion=3, ffn_shards=3,
    ) if with_vision else None
    return ContinuumModel(ContinuumConfig(
        d_model=512, d_state=128, d_embed=128, vocab_size=vocab_size,
        n_layers=10, glt_layers=7, anchor_layers=3,
        perception_layers=4, core_layers=3, output_layers=3,
        ffn_expansion=4, ffn_shards=4,
        n_heads=8, n_kv_heads=4, window_size=128,
        n_anchors=16, n_static_anchors=6,
        n_max_loops=4, halt_threshold=0.95,
        pmb_slots=48, pmb_readout=10, chunk_size=64,
        vision_config=vision_cfg,
    ))


def create_continuum_max(vocab_size: int = 16000, with_vision: bool = False) -> ContinuumModel:
    """
    Create Continuum-Max: ~100M parameters (~115M with vision).

    Tier: Large — primary training target, T4 GPU recommended.
    Arch: 12 layers (9 GLT + 3 Anchor), d_model=768, 12 heads (4 KV heads GQA)
    VRAM: ~1.5 GB (FP32), ~380 MB (INT8)
    Training: ~30-40 min on Kaggle T4 with batch=16, grad_accum=6

    Args:
        vocab_size: Vocabulary size (default 16000). Use 3834 for pretrained 4K tokenizer.
        with_vision: If True, include ViGLT vision encoder (disabled during text-only training)
    """
    vision_cfg = ContinuumVisionConfig(
        image_size=224, patch_size=16,
        d_vision=384, d_v_state=128,
        n_bi_glt_layers=5, n_anchor_layers=1,
        n_heads=6, n_kv_heads=3, spatial_window=49,
        ffn_expansion=3, ffn_shards=3,
    ) if with_vision else None
    return ContinuumModel(ContinuumConfig(
        d_model=768, d_state=192, d_embed=160, vocab_size=vocab_size,
        n_layers=12, glt_layers=9, anchor_layers=3,
        perception_layers=4, core_layers=3, output_layers=5,
        ffn_expansion=4, ffn_shards=6,
        n_heads=12, n_kv_heads=4, window_size=128,
        n_anchors=24, n_static_anchors=8,
        n_max_loops=5, halt_threshold=0.95,
        pmb_slots=64, pmb_readout=16, chunk_size=64,
        vision_config=vision_cfg,
    ))
