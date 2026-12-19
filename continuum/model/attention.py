"""
Anchor Attention and Persistent Memory Bank for Continuum SLM.

Implements Sections 7 and 12 of the architecture:
- Anchor Attention: bounded-size real softmax attention with local window + anchor tokens
- Persistent Memory Bank: content-addressed long-term memory with gated slot updates
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from continuum.model.layers import RMSNorm

# ⚡ Phase 6: FlexAttention — fused custom attention patterns
# Available in PyTorch >= 2.5; gracefully falls back to SDPA otherwise
try:
    from torch.nn.attention.flex_attention import flex_attention
    _FLEX_AVAILABLE = True
except ImportError:
    _FLEX_AVAILABLE = False


def _is_compiling() -> bool:
    """True while tracing under torch.compile.

    flex_attention only pays off when its score_mod is fused into a Triton
    kernel by the compiler. Run eagerly, it materializes the FULL scores
    matrix in eager mode (PyTorch emits a UserWarning about exactly this)
    and measures slower than SDPA's fused memory-efficient kernel —
    confirmed by pytorch/pytorch#161473. So eager execution (CPU *and* CUDA)
    defaults to the SDPA path; flex engages automatically when the model is
    torch.compile'd, or via CONTINUUM_FORCE_FLEX=1.
    """
    try:
        import torch._dynamo
        return torch._dynamo.is_compiling()
    except Exception:
        return False


# ============================================================================
# Anchor Attention (Section 7)
# ============================================================================

class AnchorAttention(nn.Module):
    """
    Bounded-size real softmax attention.

    Attends over a FIXED-SIZE set: w local window tokens + m anchor tokens.
    Anchors = static learned registers + top-k PMB readouts.
    Uses ALiBi positional bias (window only) and grouped-query attention.

    Args:
        d_model: Model dimension (192 for Nano)
        n_heads: Number of query heads (4)
        n_kv_heads: Number of key/value heads for GQA (2)
        window_size: Local window size w (48 for Nano)
        n_anchors: Total anchor count m (8 for Nano)
        n_static_anchors: Number of static learned registers (4)
        dropout: Attention dropout rate
    """

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        window_size: int = 48,
        n_anchors: int = 8,
        n_static_anchors: int = 4,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.n_anchors = n_anchors
        self.n_static_anchors = n_static_anchors
        self.n_pmb_anchors = n_anchors - n_static_anchors
        # ⚡ QUALITY: QK-norm keeps attention logits bounded at high LR.
        # Small-scale proxy work found it reduces LR sensitivity and enables
        # stable training over a wider LR range. Applied to Q and K (per head).
        self.qk_norm = bool(qk_norm)
        self.q_norm = RMSNorm(self.head_dim) if self.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if self.qk_norm else None

        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        assert n_heads % n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        assert self.head_dim * n_heads == d_model

        # ⚡ Phase 5: Fused QKV projection — 1 matmul instead of 3
        q_dim = n_heads * self.head_dim
        kv_dim = n_kv_heads * self.head_dim
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.W_qkv = nn.Linear(d_model, q_dim + 2 * kv_dim, bias=False)

        # ⚡ Phase 10: Pre-fused KV weight — single matmul for window K/V (eliminates torch.cat in hot path)
        # Uses version-based lazy refresh: only rebuilt when W_qkv.weight is modified (optimizer step).
        self._fused_kv_weight = None
        self._fused_kv_version = -1

        # Output projection
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # Static anchor registers: learnable parameters
        # These are in d_model space and get projected by W_k/W_v at each step
        self.static_anchors = nn.Parameter(
            torch.randn(n_static_anchors, d_model) * 0.02
        )

        # Track W_qkv format to avoid hasattr checks in hot path (graph-break friendly)
        self._w_qkv_format = "linear"

        # ⚡ Phase 6: FlexAttention availability (PyTorch >= 2.5)
        self._flex_available = _FLEX_AVAILABLE

        # ALiBi slopes: one per head (for window portion only)
        self._init_alibi_slopes()

        # Precompute full ALiBi bias for the window (never changes)
        # ⚡ FIX: the bias now encodes TRUE relative distance. The sliding
        # window cache keeps the NEWEST token in the LAST slot (slot s holds a
        # token that is (window_size - s) positions behind the current one),
        # so the penalty for slot s is -slope * (window_size - s): recent
        # tokens get a small penalty, the oldest slots the largest. Empty
        # slots at the front of a partially-filled window are zero K/V rows
        # sitting on the most-negative bias, so their softmax mass becomes
        # negligible instead of soaking up attention weight.
        # Shape: [1, n_heads, 1, window_size] — matches alibi_attn_mask layout
        # [1, n_heads, 1, T]; allows direct slice assignment without
        # broadcasting errors. Uses .reshape() for PyTorch 2.10+ robustness.
        # ⚡ FIX (off-by-one): the LAST slot holds the current token (distance 0)
        # and the first slot the oldest (distance window_size-1). The old
        # (window_size - slot) form gave the current token a -slope penalty and
        # every window key an extra -slope, so decode's window-vs-anchor balance
        # never matched the teacher-forced path (which uses -slope * distance).
        slots = torch.arange(self.window_size).float()
        alibi_full = -self.alibi_slopes.view(self.n_heads, 1) * ((self.window_size - 1) - slots).view(1, -1)
        self.register_buffer("alibi_bias_full", alibi_full.reshape(1, self.n_heads, 1, self.window_size))

        # Runtime flex policy: flex_attention is only a win when fused by
        # torch.compile. Eager flex (CPU *or* CUDA) materializes the full
        # scores matrix and is slower than SDPA's fused mem-efficient kernel,
        # so eager runs default to SDPA. Env overrides:
        #   CONTINUUM_FORCE_FLEX=1 → use flex even on CPU (forward-only use)
        #   CONTINUUM_NO_FLEX=1    → never use flex, even on CUDA
        self._force_flex = os.environ.get("CONTINUUM_FORCE_FLEX") == "1"
        self._no_flex = os.environ.get("CONTINUUM_NO_FLEX") == "1"

        # ⚡ FIX: Probe flex_attention ONCE at construction — but only when a GPU
        # is present (on CPU-only machines the probe itself triggers an Inductor
        # compile that fails without python3-dev, wasting seconds per module).
        # If the probe fails we silently use the SDPA path instead of crashing
        # every forward.
        if _FLEX_AVAILABLE and torch.cuda.is_available():
            try:
                _q = torch.zeros(1, self.n_heads, 2, self.head_dim)
                _k = torch.zeros(1, self.n_kv_heads, self.n_static_anchors + 2, self.head_dim)
                _sm = self._make_flex_score_mod(self.n_static_anchors, causal_mask=True)
                try:
                    flex_attention(_q, _k, _k.clone(), score_mod=_sm, enable_gqa=True)
                except TypeError:
                    # Older flex signature without enable_gqa (PyTorch 2.5)
                    flex_attention(_q, _k, _k.clone(), score_mod=_sm)
            except Exception:
                self._flex_available = False

        # Pre-norm
        self.norm = RMSNorm(d_model)

        self.dropout = nn.Dropout(dropout)

        # ⚡ OPTIMIZE: Cache compiled FlexAttention score_mod — was being recreated
        # on EVERY forward call. Now created once and reused, keyed on (anchor_count, causal_mask)
        # because anchor_count varies when pmb_readouts is present vs absent.
        # flex_attention compiles score_mod into a Triton kernel on first call.
        self._score_mod_cache = {}  # {(anchor_count, causal_mask): score_mod_fn}

        # ⚡ Phase 1 optimization: cache static anchor K/V (same for all tokens in a forward pass)
        # Regular attributes (not buffers) — these are transient per-forward-pass caches
        self._cached_static_k = None
        self._cached_static_v = None

    def invalidate_weight_cache(self):
        """Drop cached K/V-derived tensors so the next forward rebuilds them.

        ⚡ CRITICAL FIX: the fused KV cache was keyed only on W_qkv.weight._version.
        The fused AdamW optimizer (used on CUDA) updates parameters in place WITHOUT
        bumping _version, so the cached K/V weight stayed at its INITIAL value for
        the whole run: training/validation saw frozen K/V projections while reload
        (and sequential decode) used the trained W_qkv — the saved model scored near
        chance. The trainer now calls this after every optimizer step.
        """
        self._fused_kv_weight = None
        self._fused_kv_version = -1
        self._cached_static_k = None
        self._cached_static_v = None
        # Flex score_mod closures capture `self.alibi_slopes` (a buffer).
        # `.to()` REPLACES that buffer tensor, so a cached closure keeps the
        # OLD device/dtype slopes and crashes the next flex forward after a
        # move. Clear the cache here too. (SDPA path does not use it.)
        self._score_mod_cache.clear()

    def _load_from_state_dict(self, *args, **kwargs):
        """Clear derived caches whenever weights are loaded (load_state_dict may
        copy into .data without bumping _version)."""
        self.invalidate_weight_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, fn):
        """Clear derived caches whenever the module moves device/dtype.

        Cached tensors (_fused_kv_weight etc.) are created with torch.cat and are
        NOT views of W_qkv, so .to('cpu')/.cuda() moves the parameters but leaves
        the stale caches on the old device -> device-mismatch crash. Invalidate
        them here so the next forward rebuilds on the new device.
        """
        out = super()._apply(fn)
        if hasattr(self, "invalidate_weight_cache"):
            self.invalidate_weight_cache()
        return out

    def _get_fused_kv_weight(self):
        """Return pre-concatenated K+V weight, refreshed when W_qkv changes.
        
        Uses _version (PyTorch's inplace mutation counter) and explicit invalidation
        (trainer calls invalidate_weight_cache() after every optimizer step, since
        fused AdamW does not bump _version).
        Rebuilds via torch.cat only when stale — eliminates per-forward torch.cat overhead.

        ⚡ FIX: QuantizedLinear replaces W_qkv during INT8 inference and has NO .weight
        attribute — the old code crashed with AttributeError on every forward pass of a
        quantized model. Now dequantizes and slices for quantized formats too (cached,
        since quantized weights never change at runtime).
        """
        fmt = getattr(self, "_w_qkv_format", "linear")
        if fmt == "int8":
            _cached = getattr(self, "_fused_kv_quant_cache", None)
            _wdev = getattr(getattr(self.W_qkv, "weight_int8", None), "device", None)
            # ⚡ FIX (reproduced): the fused cache dtype must follow the
            # static_anchors dtype. After .to(torch.float16) a device-only
            # check reused the old FP32 fused weight -> F.linear(static,
            # fused) 'Half != float' crash. Rebuild when dtype differs too.
            _want_dtype = self.static_anchors.dtype
            if (_cached is None
                    or (_wdev is not None and _cached.device != _wdev)
                    or _cached.dtype != _want_dtype):
                w = self.W_qkv._dequantize()
                w = w.to(device=self.static_anchors.device, dtype=_want_dtype)
                self._fused_kv_quant_cache = torch.cat([
                    w[self.q_dim:self.q_dim + self.kv_dim],
                    w[self.q_dim + self.kv_dim:self.q_dim + 2 * self.kv_dim]
                ], dim=0)
            return self._fused_kv_quant_cache
        if fmt in ("int4", "quantized"):
            _cached = getattr(self, "_fused_kv_quant_cache", None)
            _wdev = getattr(getattr(self.W_qkv, "weight_int8", None), "device", None)
            if _cached is None or (_wdev is not None and _cached.device != _wdev):
                w = self.W_qkv._dequantize()
                self._fused_kv_quant_cache = torch.cat([
                    w[self.q_dim:self.q_dim + self.kv_dim],
                    w[self.q_dim + self.kv_dim:self.q_dim + 2 * self.kv_dim]
                ], dim=0)
            return self._fused_kv_quant_cache

        # ⚡ FIX (reproduced): same dtype rule for the FP32 fused cache.
        # _fused_kv_weight is a plain attribute, NOT a buffer, so .to()
        # leaves it stale even when _apply fires (e.g. buffers loaded by
        # load_state_dict after a dtype move). Rebuild on dtype mismatch.
        ver = self.W_qkv.weight._version
        _wdev = getattr(self.W_qkv.weight, "device", None)
        if (self._fused_kv_weight is None or self._fused_kv_version != ver
                or (_wdev is not None and self._fused_kv_weight.device != _wdev)
                or self._fused_kv_weight.dtype != self.W_qkv.weight.dtype):
            # ⚡ Keep autograd tracking (NO .data!) — gradients must flow through window cache
            w = self.W_qkv.weight
            self._fused_kv_weight = torch.cat([
                w[self.q_dim:self.q_dim + self.kv_dim],
                w[self.q_dim + self.kv_dim:self.q_dim + 2 * self.kv_dim]
            ], dim=0)
            self._fused_kv_version = ver
        return self._fused_kv_weight

    def _project_wqkv_rows(self, x_norm: torch.Tensor, row_start: int, row_end: int) -> torch.Tensor:
        """Project x_norm through rows [row_start:row_end] of W_qkv.

        ⚡ SPEED: W_qkv packs Q, K and V into one weight matrix, and every call
        site needs only one of the three parts. Multiplying only the needed
        rows computes the same values with less work (Q alone: a third of the
        matmul; K+V only: two thirds). Quantized layers (INT8/INT4) keep the
        full layer call so their dequantization path is unchanged.
        """
        if self._w_qkv_format == "linear":
            return F.linear(x_norm, self.W_qkv.weight[row_start:row_end])
        return self.W_qkv(x_norm)[..., row_start:row_end]

    def _project_q(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Project Q only from W_qkv. Returns [B, L, q_dim] / [B, q_dim]."""
        return self._project_wqkv_rows(x_norm, 0, self.q_dim)

    def _project_kv(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project K and V only from W_qkv, shaped [B, L, n_kv_heads, head_dim].

        Accepts x_norm of shape [B, d_model] or [B, L, d_model].
        """
        kv = self._project_wqkv_rows(
            x_norm, self.q_dim, self.q_dim + 2 * self.kv_dim
        )
        k_flat, v_flat = kv.split([self.kv_dim, self.kv_dim], dim=-1)
        if x_norm.dim() == 2:
            B = x_norm.shape[0]
            return (
                k_flat.view(B, 1, self.n_kv_heads, self.head_dim),
                v_flat.view(B, 1, self.n_kv_heads, self.head_dim),
            )
        B, L = x_norm.shape[0], x_norm.shape[1]
        return (
            k_flat.view(B, L, self.n_kv_heads, self.head_dim),
            v_flat.view(B, L, self.n_kv_heads, self.head_dim),
        )

    def _get_kv_weights(self):
        """Extract K and V weight matrices from fused W_qkv.
        
        Returns K and V weights separately for compatibility with PMB projection path.
        Uses _get_fused_kv_weight() internally — splits result back to K/V slices.
        """
        fmt = getattr(self, "_w_qkv_format", "linear")
        if fmt == "int8":
            # ⚡ FIX (reproduced): dequantized weight is always FP32, but after
            # .to(torch.float16) the static_anchors parameter is Half, so
            # F.linear(static_anchors, W_k_w) crashed 'Half != float'. Match
            # the dequantized weight to the anchor dtype/device instead.
            weight = self.W_qkv.weight_int8.float() * self.W_qkv.scale.float()
            weight = weight.to(device=self.static_anchors.device,
                               dtype=self.static_anchors.dtype)
            return (
                weight[self.q_dim:self.q_dim + self.kv_dim],
                weight[self.q_dim + self.kv_dim:self.q_dim + 2 * self.kv_dim],
            )
        elif fmt in ("int4", "quantized"):
            weight = self.W_qkv._dequantize()
            weight = weight.to(device=self.static_anchors.device,
                               dtype=self.static_anchors.dtype)
            return (
                weight[self.q_dim:self.q_dim + self.kv_dim],
                weight[self.q_dim + self.kv_dim:self.q_dim + 2 * self.kv_dim],
            )
        else:
            # ⚡ Phase 10: Use version-checked fused KV weight, then split
            fused = self._get_fused_kv_weight()
            return fused[:self.kv_dim], fused[self.kv_dim:]

    def refresh_static_cache(self):
        """Precompute static anchor K/V once per forward pass (not per token)."""
        W_k_w, W_v_w = self._get_kv_weights()
        sk = F.linear(self.static_anchors, W_k_w)
        sv = F.linear(self.static_anchors, W_v_w)
        self._cached_static_k = sk.view(self.n_static_anchors, self.n_kv_heads, self.head_dim).unsqueeze(0)
        self._cached_static_v = sv.view(self.n_static_anchors, self.n_kv_heads, self.head_dim).unsqueeze(0)

    def _init_alibi_slopes(self):
        """Initialize ALiBi slopes geometrically spaced per head."""
        # Standard ALiBi: slopes are powers of 2^(-8/n_heads * i)
        slopes = []
        for i in range(1, self.n_heads + 1):
            slope = 2 ** (-8.0 * i / self.n_heads)
            slopes.append(slope)
        self.register_buffer("alibi_slopes", torch.tensor(slopes))

    def _repeat_kv_for_gqa(self, kv: torch.Tensor) -> torch.Tensor:
        """
        Repeat KV heads to match Q head count for GQA.
        kv: [B, seq_len, n_kv_heads, head_dim]
        Returns: [B, seq_len, n_heads, head_dim]
        """
        n_groups = self.n_heads // self.n_kv_heads
        # ⚡ Phase 4: Use repeat_interleave instead of expand+reshape (avoids intermediate 5D tensor)
        return kv.repeat_interleave(n_groups, dim=2)

    def _make_flex_score_mod(self, n_anchors: int, causal_mask: bool):
        """
        Create a score_mod callback for FlexAttention.

        Encodes ALiBi position bias (recency penalty on window tokens)
        and optional causal masking — without materializing bias tensors.

        The score_mod function is JIT-compiled by PyTorch into a fused
        Triton/CUDA kernel, eliminating Python overhead per attention score.

        Mathematically equivalent to the SDPA path:
          - Anchors (kv_idx < n_anchors): score unchanged
          - Window: score -= alibi_slopes[h] * (q_idx - window_pos)
            (TRUE relative ALiBi distance — matches the flipped slot bias
            used by sequential decode and the SDPA parallel path)
          - Causal: mask when window_pos > q_idx — self-attention
            (window_pos == q_idx) is ALLOWED, matching the SDPA path's
            torch.triu(..., diagonal=1)
        """
        alibi_slopes = self.alibi_slopes  # captured as lifted parameter

        # ⚡ FIX: score_mod must be BRANCHLESS. Newer PyTorch (2.13+) traces
        # score_mod with Dynamo even in eager mode, and Python `if tensor:`
        # branches raise a fundamental Unsupported error there. Pure tensor ops
        # (where / arithmetic) trace cleanly on every version.
        if causal_mask:
            def score_mod(score, b, h, q_idx, kv_idx):
                is_anchor = kv_idx < n_anchors
                window_pos = kv_idx - n_anchors
                # Relative ALiBi: penalty grows with TRUE distance (i - j).
                # Self-attention (window_pos == q_idx) is allowed so this
                # matches the SDPA path's triu(diagonal=1) causal mask.
                biased = score - alibi_slopes[h] * (q_idx - window_pos)
                masked = torch.where(
                    window_pos > q_idx,
                    score.new_full((), float("-inf")),
                    biased,
                )
                return torch.where(is_anchor, score, masked)
            return score_mod
        else:
            def score_mod(score, b, h, q_idx, kv_idx):
                is_anchor = kv_idx < n_anchors
                window_pos = kv_idx - n_anchors
                biased = score - alibi_slopes[h] * window_pos
                return torch.where(is_anchor, score, biased)
            return score_mod

    def forward(
        self,
        x: torch.Tensor,
        window_k: torch.Tensor,
        window_v: torch.Tensor,
        pmb_readouts: Optional[torch.Tensor] = None,
        causal_mask: bool = True,
    ) -> torch.Tensor:
        """
        Single-step or sequence forward pass.

        Args:
            x: Input hidden state [B, d_model] or [B, seq_len, d_model]
            window_k: Cached window keys [B, window_size, n_kv_heads, head_dim]
            window_v: Cached window values [B, window_size, n_kv_heads, head_dim]
            pmb_readouts: PMB readout vectors [B, n_pmb_anchors, d_model] or None
            causal_mask: Whether to apply causal masking to window

        Returns:
            output: same shape as x
        """
        # Pre-norm + residual
        residual = x
        x_norm = self.norm(x)

        original_shape = x_norm.shape
        if x_norm.dim() == 2:
            x_norm = x_norm.unsqueeze(1)  # [B, 1, d_model]
            residual = residual.unsqueeze(1)  # Match dims for broadcast-safe addition
            expand_dim = True
        else:
            expand_dim = False

        B, L, _ = x_norm.shape

        # ⚡ SPEED: only Q is needed here — callers pass the window K/V, which
        # were built from the same W_qkv by update_window_cache or by the
        # parallel anchor branch. The old code projected Q+K+V and discarded
        # K and V. Multiplying only the Q rows keeps the values identical.
        q = self._project_q(x_norm).view(B, L, self.n_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)

        # Build key/value set: anchors (static + PMB) + window
        # ⚡ Phase 1: Use precomputed static K/V cache (refreshed once per forward pass)
        if self._cached_static_k is not None:
            static_k = self._cached_static_k.expand(B, -1, -1, -1)
            static_v = self._cached_static_v.expand(B, -1, -1, -1)
        else:
            W_k_w, W_v_w = self._get_kv_weights()
            static_k = F.linear(self.static_anchors, W_k_w)
            static_k = static_k.view(self.n_static_anchors, self.n_kv_heads, self.head_dim).unsqueeze(0).expand(B, -1, -1, -1)
            static_v = F.linear(self.static_anchors, W_v_w)
            static_v = static_v.view(self.n_static_anchors, self.n_kv_heads, self.head_dim).unsqueeze(0).expand(B, -1, -1, -1)

        # PMB readouts: project through K/V weights
        # ⚡ OPTIMIZE: Use fused KV weight directly (single matmul) instead of separate K/V matmuls.
        # Before: _get_kv_weights() called (returns K, V separately) → 2 separate F.linear calls.
        # After: _get_fused_kv_weight() called once → 1 F.linear call → split result.
        # Saves 1 matmul per anchor forward (significant at 102M params × 3 anchor layers).
        if pmb_readouts is not None:
            fused_w = self._get_fused_kv_weight()  # [2*kv_dim, d_model]
            pmb_kv = F.linear(pmb_readouts, fused_w)  # [B, n_pmb_anchors, 2*kv_dim]
            pmb_k, pmb_v = pmb_kv.split([self.kv_dim, self.kv_dim], dim=-1)
            pmb_k = pmb_k.view(B, self.n_pmb_anchors, self.n_kv_heads, self.head_dim)
            pmb_v = pmb_v.view(B, self.n_pmb_anchors, self.n_kv_heads, self.head_dim)
            all_k = torch.cat([static_k, pmb_k, window_k], dim=1)
            all_v = torch.cat([static_v, pmb_v, window_v], dim=1)
        else:
            all_k = torch.cat([static_k, window_k], dim=1)
            all_v = torch.cat([static_v, window_v], dim=1)

        total_kv_len = all_k.shape[1]
        anchor_count = self.n_static_anchors + (self.n_pmb_anchors if pmb_readouts is not None else 0)
        if self.k_norm is not None:
            all_k = self.k_norm(all_k)

        # ⚡ Phase 6: FlexAttention — fused Triton kernel for custom attention patterns.
        # Uses score_mod for ALiBi + causal masking instead of materializing bias tensors.
        # Removes: bias tensor allocation, tensor.cat for mask, manual GQA repeat,
        #          and the associated CPU-GPU sync points (graph breaks).
        # Falls back to SDPA for single-token inference (L==1), older PyTorch,
        # or eager execution — uncompiled flex is SLOWER than SDPA (it
        # materializes the full scores matrix; see _is_compiling docstring).
        # Flex engages automatically under torch.compile tracing, or when
        # forced via CONTINUUM_FORCE_FLEX=1.
        use_flex = (
            self._flex_available
            and L > 1
            and not self._no_flex
            and (self._force_flex or (q.is_cuda and _is_compiling()))
        )
        if use_flex:
            # ⚡ OPTIMIZE: Use cached score_mod keyed on (anchor_count, causal_mask)
            # anchor_count differs when pmb_readouts is present vs absent — must key on both.
            cache_key = (anchor_count, causal_mask)
            if cache_key not in self._score_mod_cache:
                self._score_mod_cache[cache_key] = self._make_flex_score_mod(anchor_count, causal_mask)
            score_mod = self._score_mod_cache[cache_key]

            # Try with explicit enable_gqa first (PyTorch 2.6+),
            # fall back to auto-detection (PyTorch 2.5 — detects GQA from head count mismatch)
            try:
                output = flex_attention(
                    q.transpose(1, 2),      # [B, n_heads, L, hd]
                    all_k.transpose(1, 2),  # [B, n_kv_heads, T, hd] — GQA native!
                    all_v.transpose(1, 2),  # [B, n_kv_heads, T, hd]
                    score_mod=score_mod,
                    enable_gqa=True,
                )
            except TypeError:
                output = flex_attention(
                    q.transpose(1, 2),
                    all_k.transpose(1, 2),
                    all_v.transpose(1, 2),
                    score_mod=score_mod,
                )
            output = output.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)
        else:
            # Fallback: repeat K/V for GQA + SDPA with manual bias mask
            all_k = self._repeat_kv_for_gqa(all_k)
            all_v = self._repeat_kv_for_gqa(all_v)

            # ⚡ OPTIMIZE: Build attention mask with minimal allocations.
            # Before: 4 separate tensor allocations (anchor_bias, full_bias, causal_float, ones).
            # After: 1 pre-allocated tensor + 1 triu call. Saves 2-3 allocs per anchor forward.
            ws_len = total_kv_len - anchor_count
            slopes = self.alibi_slopes.to(device=x.device, dtype=q.dtype)

            if causal_mask and L > 1 and ws_len == L:
                # ⚡ FIX: TRUE relative ALiBi for the parallel (teacher-forced)
                # path. The window keys here are exactly the current chunk
                # (key j sits at chunk position j), so query i must receive a
                # penalty of -slope*(i - j) — exactly what sequential decode
                # computes from the flipped slot bias. Training and inference
                # attention semantics are now equivalent, not just
                # shape-compatible. Mask [1, H, L, T] broadcasts with scores
                # [B, H, L, T] over the batch dim.
                pos = torch.arange(L, device=x.device, dtype=q.dtype)
                # ⚡ FIX: this used to be pos[j] - pos[i], i.e. NEGATIVE for every
                # visible (j <= i) key and clamped to 0. The teacher-forced path
                # therefore had NO ALiBi penalty at all, while decode applied a
                # real recency decay — a silent train/inference mismatch. The
                # distance that matters is i - j.
                rel_dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)  # [L, L] dist[i,j] = i-j
                alibi_attn_mask = torch.zeros(
                    1, self.n_heads, L, total_kv_len, device=x.device, dtype=q.dtype
                )
                alibi_attn_mask[:, :, :, anchor_count:] = \
                    -slopes.view(self.n_heads, 1, 1) * rel_dist.unsqueeze(0)
                # Causal: mask strictly-future window keys (self-attention allowed,
                # matching the flex score_mod and sequential decode semantics)
                alibi_attn_mask[:, :, :, anchor_count:] += torch.triu(
                    torch.full((L, L), float('-inf'), device=x.device, dtype=q.dtype),
                    diagonal=1
                )
                # ⚡ FIX (train/inference mismatch): Anchor Attention is a LOCAL
                # window of w tokens plus the anchors. This teacher-forced path
                # keyed over the WHOLE chunk (all L previous tokens), so training
                # gave the model hundreds of past tokens while decode only ever
                # exposes the last `window_size` (the sliding cache). Mask keys
                # older than the window so parallel == sequential: key j is
                # visible to query i only while i - j < window_size.
                alibi_attn_mask[:, :, :, anchor_count:] += torch.where(
                    rel_dist >= self.window_size,
                    torch.full_like(rel_dist, float('-inf')),
                    torch.zeros_like(rel_dist),
                ).unsqueeze(0).unsqueeze(0)
            else:
                # Single-token decode (L == 1, causal_mask=False): the window
                # cache is a sliding buffer whose LAST slot is the newest
                # token, so alibi_bias_full's slot→distance mapping yields
                # exact relative distances — including for partially-filled
                # windows, where the empty front slots (zero K/V rows) land on
                # the most-negative bias and contribute ~no softmax mass.
                alibi_attn_mask = torch.zeros(1, self.n_heads, 1, total_kv_len, device=x.device, dtype=q.dtype)
                if ws_len > 0:
                    if ws_len <= self.window_size:
                        # ⚡ FIX: the NEWEST key is always the LAST slot, so a
                        # partial window (parallel prefill with L < window_size)
                        # must take the LAST ws_len biases. Taking the first
                        # ws_len gave the current token the distance of the
                        # oldest slot, so a 1-token prefill scored very
                        # differently from the token-by-token path.
                        alibi_attn_mask[:, :, :, anchor_count:] = \
                            self.alibi_bias_full.to(device=x.device, dtype=q.dtype)[:, :, :, -ws_len:]
                        # ⚡ FIX (empty window slots): a fresh cache is zeros and
                        # fills from the END. ALiBi alone does NOT hide those
                        # rows — the smallest slope (2^-8) barely decays, so 47
                        # zero V rows soaked up nearly all attention weight and
                        # the first ~window_size tokens of every reply were
                        # computed from near-zero context. Mask unfilled slots
                        # (zero K rows) outright; the teacher-forced path never
                        # had them, so parallel and decode finally agree.
                        # Per-SLOT mask (batched decode keeps every item's cache
                        # at the same fill level, and the bias is shared anyway).
                        empty = (window_k.abs().sum(dim=-1).sum(dim=-1) == 0).any(dim=0)  # [ws_len]
                        if bool(empty.any()):
                            alibi_attn_mask[:, :, :, anchor_count:] = alibi_attn_mask[:, :, :, anchor_count:] + torch.where(
                                empty.view(1, 1, 1, ws_len),
                                torch.full((1, 1, 1, ws_len), float('-inf'), device=x.device, dtype=q.dtype),
                                torch.zeros((1, 1, 1, ws_len), device=x.device, dtype=q.dtype),
                            )
                    else:
                        # Defensive: more window keys than the persistent cache
                        # size (no current caller). Keep the slot→distance
                        # mapping so shapes and recency ordering still line up.
                        distances = torch.arange(ws_len, device=x.device, dtype=q.dtype)
                        dyn = -slopes.view(self.n_heads, 1) * (ws_len - distances).view(1, -1)
                        alibi_attn_mask[:, :, :, anchor_count:] = dyn.reshape(1, self.n_heads, 1, ws_len)

                if causal_mask and L > 1:
                    # Causal with ws_len != L (no current caller): keep strict
                    # causal masking; bias remains slot-based.
                    causal_mask_tensor = torch.zeros(L, total_kv_len, device=x.device, dtype=q.dtype)
                    causal_mask_tensor[:, anchor_count:] = torch.triu(
                        torch.full((L, ws_len), float('-inf'), device=x.device, dtype=q.dtype),
                        diagonal=1
                    )
                    alibi_attn_mask = alibi_attn_mask + causal_mask_tensor.unsqueeze(0)

            output = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                all_k.transpose(1, 2),
                all_v.transpose(1, 2),
                attn_mask=alibi_attn_mask.to(dtype=q.dtype),
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            output = output.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)

        # Output projection
        output = self.W_o(output)

        # Residual connection
        output = output + residual

        # Restore original shape
        if expand_dim:
            output = output.squeeze(1)

        return output

    def update_window_cache(
        self,
        x: torch.Tensor,
        window_k: torch.Tensor,
        window_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update the sliding window K/V cache with a new token.

        Args:
            x: New token hidden state [B, d_model]
            window_k: Current window keys [B, window_size, n_kv_heads, head_dim]
            window_v: Current window values [B, window_size, n_kv_heads, head_dim]

        Returns:
            new_window_k, new_window_v: Updated caches (shifted left + new token appended)
        """
        x_norm = self.norm(x)
        B = x.shape[0]

        # ⚡ SPEED: the cache needs K and V only (Q is not stored here), so
        # project just the K/V rows of W_qkv. Same values, less work.
        new_k, new_v = self._project_kv(x_norm)

        # Shift window left, append new token
        # Note: torch.roll + in-place was tried but causes autograd version issues
        # in sequential forward path. torch.cat is safe — creates fresh tensor.
        new_window_k = torch.cat([window_k[:, 1:, :, :], new_k], dim=1)
        new_window_v = torch.cat([window_v[:, 1:, :, :], new_v], dim=1)

        return new_window_k, new_window_v

    def init_window_cache(self, batch_size: int, device: str = "cpu",
                          dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create a fresh zero-initialized window cache."""
        shape = (batch_size, self.window_size, self.n_kv_heads, self.head_dim)
        return (torch.zeros(*shape, device=device, dtype=dtype),
                torch.zeros(*shape, device=device, dtype=dtype))


# ============================================================================
# Persistent Memory Bank (Section 12)
# ============================================================================

class PersistentMemoryBank(nn.Module):
    """
    Content-addressed long-term memory with gated slot updates.

    A single shared bank of S slots, each a d_mem-dimensional vector.
    Written once per K-token chunk via content-similarity-based gated update.
    Read by Anchor Attention layers as part of their anchor set.

    Args:
        n_slots: Number of memory slots S (16 for Nano)
        d_mem: Memory slot dimension (d_model = 192 for Nano)
        n_readout: Number of top-k slots to read (n_pmb_anchors = 4 for Nano)
    """

    def __init__(self, n_slots: int = 16, d_mem: int = 192, n_readout: int = 4):
        super().__init__()
        self.n_slots = n_slots
        self.d_mem = d_mem
        self.n_readout = n_readout

        # Memory slots: learnable initial content
        self.slots = nn.Parameter(torch.randn(n_slots, d_mem) * 0.02)

        # Update gate: [slot_vector; chunk_summary] -> single scalar gate
        self.W_update = nn.Linear(2 * d_mem, 1)

        # Write similarity projection (optional: learn to weight dimensions)
        self.write_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem)))

        # Initialize
        nn.init.normal_(self.W_update.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.W_update.bias)

        # ⚡ FIX: snapshot the slot content the bank was built OR with (and
        # refresh it whenever weights are loaded). reset() puts the bank back
        # to this state. It used to call nn.init.normal_, which re-RANDOMISED
        # the slots — so every new conversation (start_conversation() →
        # pmb.reset()) threw away the slot values learned in training. Plain
        # attribute, not a buffer: the checkpoint state_dict is unchanged.
        self._slot_init = self.slots.detach().clone()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Keep the reset snapshot in sync with loaded weights."""
        key = prefix + "slots"
        if key in state_dict:
            self._slot_init = state_dict[key].detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def read(self, query: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
        """
        Read top-k most similar slots given a query.

        Args:
            query: [B, d_mem] — typically the pre-projection hidden state
                   or pooled Q vectors
            k: Number of slots to return (default: self.n_readout)

        Returns:
            readouts: [B, k, d_mem] — top-k slot vectors
        """
        if k is None:
            k = self.n_readout

        B = query.shape[0]

        # Scaled dot-product similarity
        similarity = self.write_scale * torch.matmul(
            query, self.slots.T
        )  # [B, n_slots]

        # Top-k selection (differentiable soft top-k)
        # For inference: hard top-k. For training: this is called during attention,
        # and gradients flow through the selected slots via the attention mechanism.
        _, top_indices = torch.topk(similarity, k, dim=-1)  # [B, k]

        # Gather top-k slots
        readouts = self.slots[top_indices]  # [B, k, d_mem]

        return readouts

    def write(self, chunk_summary: torch.Tensor) -> None:
        """
        Write a chunk summary into the memory bank via content-addressed gated update.
        ⚡ Phase 1: Vectorized — all slots updated in parallel (no Python loop).

        Args:
            chunk_summary: [B, d_mem] — pooled representation of last K tokens
        """
        B = chunk_summary.shape[0]

        # Compute similarity between chunk summary and all slots
        similarity = self.write_scale * torch.matmul(
            chunk_summary, self.slots.T
        )  # [B, n_slots]

        # Softmax addressing weights
        addressing = F.softmax(similarity, dim=-1)  # [B, n_slots]

        # ⚡ Vectorized: batch all slots into [B, n_slots, d_mem]
        slots_expanded = self.slots.unsqueeze(0).expand(B, -1, -1)  # [B, n_slots, d_mem]

        # Update gate input: [slot; chunk_summary] for all slots
        chunk_expanded = chunk_summary.unsqueeze(1).expand(-1, self.n_slots, -1)  # [B, n_slots, d_mem]
        gate_input = torch.cat([slots_expanded, chunk_expanded], dim=-1)  # [B, n_slots, 2*d_mem]

        # All update gates simultaneously: [B, n_slots, 1]
        update_gates = torch.sigmoid(self.W_update(gate_input))  # [B, n_slots, 1]

        # Effective update: addressing_weight * update_gate
        effective_updates = addressing.unsqueeze(-1) * update_gates  # [B, n_slots, 1]

        # New slots: (1 - effective) * old + effective * chunk_summary
        # Average across batch dimension
        retain = (1 - effective_updates).mean(0)  # [n_slots, 1]
        update = (effective_updates * chunk_expanded).mean(0)  # [n_slots, d_mem]

        new_slots = retain * self.slots + update

        # In-place update all slots at once
        self.slots.data.copy_(new_slots.data)

    def reset(self):
        """Reset all slots to their initial learned values.

        ⚡ FIX: restores the build-time / checkpoint-loaded slot content
        instead of drawing fresh random values, so a new conversation starts
        from the memory state the model was actually trained with.
        """
        self.slots.data.copy_(self._slot_init.to(self.slots.device, self.slots.dtype))

    def serialize(self) -> torch.Tensor:
        """Return slots as a flat tensor for save/load."""
        return self.slots.data.clone()

    def deserialize(self, saved_slots: torch.Tensor):
        """Load slots from a saved tensor."""
        self.slots.data.copy_(saved_slots)



