"""
Parallel Associative Scan for GLT Training (Section 6, 18).

The GLT recurrence:
    S_t = diag(gamma_t) * S_{t-1} + diag(iota_t) * B_t

is a first-order linear recurrence: S_t = a_t ⊙ S_{t-1} + b_t
where ⊙ is row-wise scaling and + is matrix addition.

The combine operator for two adjacent steps is:
    (a2, b2) ∘ (a1, b1) = (a2 ⊙ a1, a2 ⊙ b1 + b2)

This is associative, enabling O(log n) parallel prefix scan.

FIX: Double-buffering — clone a/b at each while-loop iteration.
Read from original, inplace-write to clone. This prevents autograd
version mismatch because clone tensors are fresh (no saved context).
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional

# Cache for the [L, L] causal/decay index masks used by the einsum scan.
# Keyed by (L, device); holds at most a couple of tiny bool tensors.
_GLT_MASK_CACHE = {}


def _associative_scan_core(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """
    Kogge-Stone parallel prefix scan (core implementation).

    Args:
        a: Decay gates [B, L, D]
        b: Gated inputs [B, L, D, D]

    Returns:
        Accumulated states [B, L, D, D]

    ⚡ FIX (training speed): purely FUNCTIONAL combine. The old code cloned
    the whole [B, L, D, D] buffer and wrote updated slices in-place every
    round — profiling showed aten::copy_ (~400ms/step) + the
    CopySlices/slice_backward machinery (~260ms/step) dominating T4 training.
    torch.cat keeps autograd graphs lean (no per-round full-buffer copies,
    no CopySlices) with bit-identical values.

    ⚡ FIX: the b-update must scale by the PRE-UPDATE a (this segment's own
    a2), not the cumulative product. The combine operator is
    (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2) — both halves use a2. Using the
    already-cumprod'd a double-counted the decay and made every step diverge
    from the sequential recurrence (err ~2.2 at L=33; now 4.4e-16).
    """
    step = 1
    while step < b.shape[1]:
        # Vectorized: all (i, i-step) pairs in one shot; prefix stays put.
        a_prev = a
        a = torch.cat([a[:, :step], a[:, step:] * a[:, :-step]], dim=1)
        b = torch.cat([b[:, :step],
                       a_prev[:, step:].unsqueeze(3) * b[:, :-step] + b[:, step:]],
                      dim=1)
        step *= 2

    return b


def associative_scan(
    gammas: torch.Tensor,
    inputs: torch.Tensor,
    reverse: bool = False,
) -> torch.Tensor:
    """
    Parallel prefix scan for GLT state evolution.

    Uses DOUBLE-BUFFERING to prevent autograd version corruption.

    Args:
        gammas: Decay gate vectors [B, L, d_state]
        inputs: Gated outer products [B, L, d_state, d_state]
        reverse: If True, scan from right to left

    Returns:
        states: All intermediate states [B, L, d_state, d_state]
    """
    if reverse:
        gammas = torch.flip(gammas, dims=[1])
        inputs = torch.flip(inputs, dims=[1])

    B, L, D, _ = inputs.shape
    states = _associative_scan_core(gammas, inputs)

    if reverse:
        states = torch.flip(states, dims=[1])

    return states


def _chunked_scan_with_initial_state(
    gamma_chunk: torch.Tensor,
    input_chunk: torch.Tensor,
    initial_state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run associative scan on a single chunk with an optional initial state.

    The scan combines initial_state with the chunk's inputs:
        S_0 = initial_state (if provided)
        S_t = gamma_t * S_{t-1} + input_t   for t in chunk

    We handle initial_state by prepending it to the chunk (reducing it
    to the standard no-initial-state case).

    Args:
        gamma_chunk: [B, C, D]
        input_chunk: [B, C, D, D]
        initial_state: [B, D, D] or None

    Returns:
        chunk_states: [B, C, D, D] (states at each position in the chunk)
        final_state: [B, D, D] (state after the last position)
    """
    B, C, D, _ = input_chunk.shape

    if initial_state is None:
        # No initial state — just run the scan directly
        chunk_states = _associative_scan_core(gamma_chunk, input_chunk)
        final_state = chunk_states[:, -1, :, :]
        return chunk_states, final_state

    # Prepend initial state to make it a zero-state scan
    # S[-1] = initial_state, then S[0] = gamma[0] * S[-1] + input[0]
    # Equivalent to: prepend gamma=1, input=initial_state, then scan + trim

    # Expand initial_state to match chunk layout
    init_gamma = torch.ones(B, 1, D, device=gamma_chunk.device, dtype=gamma_chunk.dtype)
    init_input = initial_state.unsqueeze(1)  # [B, 1, D, D]

    # Concatenate: [initial | chunk]
    full_gamma = torch.cat([init_gamma, gamma_chunk], dim=1)   # [B, 1+C, D]
    full_input = torch.cat([init_input, input_chunk], dim=1)   # [B, 1+C, D, D]

    # Run scan on the combined sequence
    full_states = _associative_scan_core(full_gamma, full_input)

    # Trim the initial state position — we only want the chunk's states
    chunk_states = full_states[:, 1:, :, :]   # [B, C, D, D]
    final_state = full_states[:, -1, :, :]     # [B, D, D]

    return chunk_states, final_state


def _compute_chunked_outer_product_and_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    chunk_size: int = 32,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Chunked GLT: compute outer product + scan in chunks to reduce peak VRAM.

    Instead of materializing the full [B, L, D, D] outer product, we:
    1. Process the sequence in chunks of `chunk_size`
    2. For each chunk: compute outer product [B, C, D, D], scan it, get final state
    3. Carry final state to next chunk as initial state
    4. Collect per-position outputs

    Peak memory: [B, chunk_size, D, D] instead of [B, L, D, D]

    ⚡ FIX: the scan itself now runs in FP32 — same stability guarantee as
    the non-chunked path (which casts gamma/inputs to fp32). Previously the
    chunked path scanned in the INPUT dtype, i.e. fp16 under AMP, where
    gamma^C products across a chunk can silently under/overflow and corrupt
    the recurrence on exactly the long CUDA training runs that use this path.

    Args:
        k, v, q, gamma, iota: [B, L, D]
        chunk_size: Number of positions per chunk (any size — Kogge-Stone
                    handles arbitrary lengths via step-doubling)
        initial_state: Optional [B, D, D] S_0 to seed the carry with

    Returns:
        outputs: [B, L, d_state] (h = states @ q)
        final_state: [B, D, D]
    """
    B, L, D = k.shape

    # NOTE: Kogge-Stone covers all prefix distances in ceil(log2 L) rounds for
    # ANY L — the old power-of-2 padding only wasted up to 2x compute.

    # Pad sequence to multiple of chunk_size
    n_chunks = (L + chunk_size - 1) // chunk_size
    pad_len = n_chunks * chunk_size - L

    if pad_len > 0:
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        q = F.pad(q, (0, 0, 0, pad_len))
        # ⚡ FIX: pad gamma with ONES (identity decay), not zeros. A padded
        # gamma of 0 zeroes the carried state at the first pad step, so the
        # returned final_state came back all zeros whenever L % chunk_size
        # != 0, and gradients to earlier chunks were severed. With gamma=1
        # and iota/k/v/q = 0 the padded steps are a true no-op: S is carried
        # through unchanged.
        gamma = F.pad(gamma, (0, 0, 0, pad_len), value=1.0)
        iota = F.pad(iota, (0, 0, 0, pad_len))
        L_padded = L + pad_len
    else:
        L_padded = L

    # Clamp for FP16 safety
    k_safe = k.clamp(min=-16.0, max=16.0)
    v_safe = v.clamp(min=-16.0, max=16.0)

    all_outputs = []
    # ⚡ FIX: seed the carry with the caller's initial_state. It used to be
    # dropped on the floor, so a caller resuming from a carried state got a
    # fresh-state result with no error. Seeded BEFORE the loop so chunk 0
    # picks it up; the loop then overwrites it with each chunk's final state.
    running_state = initial_state

    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size

        # Slice chunk
        k_c = k_safe[:, start:end, :]        # [B, C, D]
        v_c = v_safe[:, start:end, :]        # [B, C, D]
        q_c = q[:, start:end, :]             # [B, C, D]
        gamma_c = gamma[:, start:end, :]     # [B, C, D]
        iota_c = iota[:, start:end, :]       # [B, C, D]

        # Compute outer product for this chunk only: [B, C, D, D]
        outer_c = k_c.unsqueeze(-1) @ v_c.unsqueeze(-2)
        gated_input_c = iota_c.unsqueeze(-1) * outer_c

        # ⚡ FIX: scan in FP32 (see docstring). The carried state stays fp32
        # across chunks; only the readout is cast back to the input dtype.
        scan_dtype = torch.float32
        chunk_states, running_state = _chunked_scan_with_initial_state(
            gamma_c.to(scan_dtype),
            gated_input_c.to(scan_dtype),
            running_state.to(scan_dtype) if running_state is not None else None,
        )  # chunk_states: [B, C, D, D] fp32, running_state: [B, D, D] fp32

        # Compute output: h = states @ q (readout in input dtype — single
        # small GEMM, no accumulation risk)
        h_c = (chunk_states.to(k.dtype) @ q_c.unsqueeze(-1)).squeeze(-1)  # [B, C, D]
        all_outputs.append(h_c)

    # Remove padding from output
    outputs = torch.cat(all_outputs, dim=1)[:, :L, :]  # [B, L, D]

    return outputs, running_state.to(k.dtype)


def _glt_scan_einsum_with_state(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact O(L^2) re-formulation of the GLT parallel scan (readout + state).

    The recurrence S_t = gamma_t ⊙ S_{t-1} + iota_t ⊙ (k_t ⊗ v_t) has the
    closed form, with P_t = Π_{m<=t} gamma_m:

        S_t = P_t ⊙ S_0 + Σ_{j<=t} (P_t/P_j) ⊙ iota_j ⊙ (k_j ⊗ v_j)

    so the readout h_t = S_t q_t equals

        h_t = P_t ⊙ (S_0 q_t) + Σ_{j<=t} (P_t/P_j) ⊙ iota_j ⊙ k_j · (v_j · q_t)

    Computing that needs O(L^2) D-vectors per layer instead of the Kogge-Stone
    scan's O(L log L) full [B, L, D, D] passes. Profiling on a T4 showed the
    cat/slice scan chain (forward elementwise + its slice_backward) at
    ~850 ms/step for batch 24 / L=64; this formulation is ~4-6x less memory
    traffic and an order of magnitude fewer kernel launches, with identical
    values: decay products are accumulated in fp32, and the ratios P_t/P_j
    are always <= 1 (gamma <= 1), so no overflow is possible. Under AMP the
    two batched matmuls run on tensor cores like any attention layer.

    Args:
        k, v, q, gamma, iota: [B, L, D]
        initial_state: [B, D, D] or None (the S_0 term)

    Returns:
        h: [B, L, D]
        final_state: [B, D, D]
    """
    dtype = k.dtype

    # v_j · q_t scores — [B, L, L] batched matmul
    scores = torch.einsum("bld,btd->blt", v, q)

    # Decay chains R[b,j,t,d] = Π_{m=j+1..t} gamma[b,m,d], built with a
    # causal-masked cumulative product along t — NO division. A prefix
    # product P_t/P_j would hit exact 0/0 = NaN whenever a long chain of
    # small gamma underflows fp32 to zero (CI caught this: non-finite
    # logits), whereas a cumprod decay that underflows to 0 is simply
    # "fully decayed" — the correct semantics. Values are in [0, 1].
    L = gamma.shape[1]
    # ⚡ PERF: the two [L, L] index masks depend only on (L, device), so they
    # are cached instead of rebuilt on every layer/step (2 arange + 2 cmp per
    # GLT layer per forward, previously). Pure metadata — no autograd, no
    # correctness impact.
    _mc = _GLT_MASK_CACHE.setdefault((L, gamma.device), None)
    if _mc is None:
        j_idx = torch.arange(L, device=gamma.device)
        _mc = (
            j_idx.unsqueeze(1) < j_idx.unsqueeze(0),   # after [L, L] m > j
            j_idx.unsqueeze(1) <= j_idx.unsqueeze(0),  # ge    [L, L] j <= t
        )
        _GLT_MASK_CACHE[(L, gamma.device)] = _mc
    after, ge = _mc

    # Causal mask: t < j means position j is in the FUTURE of t and must
    # contribute nothing (the empty product would otherwise evaluate to 1).
    # CI caught this as a 145-magnitude output drift vs the sequential
    # recurrence — future tokens were leaking into every readout.
    # ⚡ PERF: applied to `scores` ([B, L, L]) rather than to R ([B, L, L, D]).
    # Multiplying the 4-D decay tensor by a broadcast mask touched D times more
    # memory than the 3-D score tensor for the identical result, since R is
    # only ever consumed through `scores` in the readout. Bit-identical.
    scores = scores * ge.to(scores.dtype)

    # ⚡ FIX (FP16 AMP precision): compute the decay product in FP32, then
    # cast the finished decay tensor back to the input dtype. Under autocast
    # gamma arrives in FP16. An FP16 cumprod underflows to 0 after ~16-20
    # steps (0.5^20 is below the FP16 normal minimum), so on a T4 the GLT
    # recurrence could not carry information past a few dozen tokens, while
    # FP32 decode kept the whole decay. Same recurrence, full precision.
    gamma_decay = gamma.float() if gamma.dtype != torch.float32 else gamma

    # Scalar 1.0 instead of torch.ones_like(g) — avoids materialising a full
    # [B, 1, L, D] tensor just to fill it with ones.
    M = torch.where(after.view(1, L, L, 1), gamma_decay.unsqueeze(1), 1.0)
    R = M.cumprod(dim=2)  # [B, L, L, D] (FP32)
    R = R.to(scores.dtype)  # decay values guarded; multiply in compute dtype

    # h[b,t,d] = Σ_j (iota_j ⊙ k_j)[b,j,d] · R[b,j,t,d] · scores[b,j,t]
    term = R * scores.unsqueeze(-1) * (k * iota).unsqueeze(2)  # [B, L, L, D]
    h = term.sum(dim=1)  # [B, L, D]

    # Final recurrent state: S_L = Σ_j R[:,j,L,:] ⊙ iota_j ⊙ (k_j ⊗ v_j)
    RL = R[:, :, -1, :]  # [B, L, D] — decay from position j+1..L
    final_state = torch.einsum("bld,ble->bde", RL * (iota * k).to(R.dtype), v)  # [B, D, D]

    if initial_state is not None:
        # S_0 term: P_t ⊙ (S_0 @ q_t), P_t = Π_{m<=t} gamma_m (fp32 cumprod;
        # underflow to 0 = fully decayed, which is correct).
        P = torch.cumprod(gamma.to(torch.float32), dim=1)  # [B, L, D] fp32
        h0 = torch.einsum("bde,bte->btd", initial_state.to(dtype), q)
        h = h + P.to(dtype) * h0
        final_state = final_state + P[:, -1, :].unsqueeze(-1) * initial_state.to(dtype)

    return h, final_state


def _glt_intra_chunk_einsum(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Einsum scan of short chunks, batched over (batch * n_chunks).

    Inputs are [M, C, D] and the result is the exact same formula as
    _glt_scan_einsum_with_state WITHOUT the initial-state term: the
    intra-chunk readout h [M, C, D] and the state at the chunk end [M, D, D].
    """
    dtype = k.dtype

    scores = torch.einsum("bld,btd->blt", v, q)

    L = gamma.shape[1]
    _mc = _GLT_MASK_CACHE.get((L, gamma.device))
    if _mc is None:
        j_idx = torch.arange(L, device=gamma.device)
        _mc = (
            j_idx.unsqueeze(1) < j_idx.unsqueeze(0),   # after [L, L] m > j
            j_idx.unsqueeze(1) <= j_idx.unsqueeze(0),  # ge    [L, L] j <= t
        )
        _GLT_MASK_CACHE[(L, gamma.device)] = _mc
    after, ge = _mc

    scores = scores * ge.to(scores.dtype)
    gamma_decay = gamma.float() if gamma.dtype != torch.float32 else gamma
    M = torch.where(after.view(1, L, L, 1), gamma_decay.unsqueeze(1), 1.0)
    R = M.cumprod(dim=2).to(scores.dtype)

    term = R * scores.unsqueeze(-1) * (k * iota).unsqueeze(2)
    h = term.sum(dim=1)

    RL = R[:, :, -1, :]
    final_state = torch.einsum("bld,ble->bde", RL * (iota * k).to(R.dtype), v)
    return h, final_state


def _glt_scan_einsum_vec_chunked_with_state(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    chunk_size: int,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized exact chunked einsum scan (same values, fewer kernel launches).

    The reference chunked scan runs one Python loop step per chunk, and each
    step launches ~25 small kernels (einsum, mask, where, cumprod, mul, sum,
    einsum...). The intra-chunk math is identical for every chunk, so it is
    batched into ONE call over [B * n_chunks, C, D]. Only the tiny state
    carry ([B, D, D], D = d_state) stays sequential, 12 steps at L = 384,
    C = 32 instead of 12 full scan passes.

    Padding: the sequence is padded to a multiple of chunk_size with gamma=1
    and zero inputs. A padded step is an identity (state carried through),
    so values for real positions are unchanged.
    """
    B, L, D = k.shape
    C = chunk_size
    n_chunks = (L + C - 1) // C
    pad_len = n_chunks * C - L
    if pad_len > 0:
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        q = F.pad(q, (0, 0, 0, pad_len))
        gamma = F.pad(gamma, (0, 0, 0, pad_len), value=1.0)
        iota = F.pad(iota, (0, 0, 0, pad_len))

    L_pad = n_chunks * C
    k_b = k.reshape(B, n_chunks, C, D).reshape(B * n_chunks, C, D)
    v_b = v.reshape(B, n_chunks, C, D).reshape(B * n_chunks, C, D)
    q_b = q.reshape(B, n_chunks, C, D).reshape(B * n_chunks, C, D)
    g_b = gamma.reshape(B, n_chunks, C, D).reshape(B * n_chunks, C, D)
    i_b = iota.reshape(B, n_chunks, C, D).reshape(B * n_chunks, C, D)

    h_intra, fs_intra = _glt_intra_chunk_einsum(k_b, v_b, q_b, g_b, i_b)
    h_intra = h_intra.reshape(B, n_chunks, C, D)
    fs_intra = fs_intra.reshape(B, n_chunks, D, D)

    # Per-position decay inside the chunk: P[b,n,t,d] = prod_{m<=t} gamma.
    gamma_chunks = gamma.reshape(B, n_chunks, C, D)
    P = torch.cumprod(gamma_chunks.float(), dim=2)  # [B, n_chunks, C, D] fp32
    P_last = P[:, :, -1, :]                  # [B, n_chunks, D]

    dtype = k.dtype
    if initial_state is not None:
        S = initial_state.float()
    else:
        S = torch.zeros(B, D, D, device=k.device, dtype=torch.float32)

    carry_in = torch.empty(B, n_chunks, D, D, device=k.device, dtype=torch.float32)
    for n in range(n_chunks):
        carry_in[:, n] = S
        # Same rounding order as the reference: fp32 carry, dtype cast when
        # the initial state enters the readout / chunk-end formula.
        S = fs_intra[:, n].float() + P_last[:, n].unsqueeze(-1) * S.to(dtype).float()

    # Inter-chunk readout: P_t * (S_in @ q_t), one batched einsum.
    h0 = torch.einsum("bnde,bnte->bntd", carry_in.to(dtype), q_b.reshape(B, n_chunks, C, D))
    h = h_intra + P.to(dtype) * h0
    h = h.reshape(B, L_pad, D)[:, :L, :]

    return h, S.to(dtype)


def _glt_scan_einsum_chunked_with_state(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    chunk_size: int,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked version of the O(L^2) einsum scan (speed + VRAM).

    A linear recurrence can be stopped at any position and resumed from the
    state reached there, so splitting the sequence into chunks of
    `chunk_size` and carrying `final_state` from one chunk to the next gives
    exactly the same values as one long scan. The work drops from
    O(L^2 * D) to O(L * chunk_size * D): at L=384 and chunk 128 that is 3x
    less compute and 3x less memory for the dominant [B, L, L, D] tensors.
    Quality is unchanged — this is the same recurrence, evaluated in pieces.

    Args:
        k, v, q, gamma, iota: [B, L, D]
        chunk_size: positions per chunk
        initial_state: [B, D, D] or None (state at position 0)

    Returns:
        h: [B, L, D]
        final_state: [B, D, D]
    """
    L = k.shape[1]
    if chunk_size >= L:
        return _glt_scan_einsum_with_state(k, v, q, gamma, iota, initial_state)

    # ⚡ SPEED (math identical): run all chunks in one batched call and keep
    # only the small [B, D, D] state carry sequential. Same recurrence, same
    # FP32 carry, same rounding order; verified against the loop version.
    if getattr(_glt_scan_einsum_chunked_with_state, "_use_vec", True):
        return _glt_scan_einsum_vec_chunked_with_state(
            k, v, q, gamma, iota, chunk_size=chunk_size,
            initial_state=initial_state,
        )

    # ⚡ SPEED/PRECISION: keep the carried state in FP32 between chunks. The
    # scan already computes in FP32; the old code cast the state back to the
    # input dtype (FP16 under AMP) at every chunk boundary, so a small chunk
    # added a rounding step per boundary. With an FP32 carry, moving from a
    # 128-token chunk to 64 (half the scan compute, see _glt_einsum_chunk)
    # changes the result by FP32 rounding only — the recurrence is the same.
    state = initial_state.float() if initial_state is not None else None
    outputs = []
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        h_c, state_out = _glt_scan_einsum_with_state(
            k[:, start:end], v[:, start:end], q[:, start:end],
            gamma[:, start:end], iota[:, start:end],
            initial_state=state,
        )
        state = state_out.float()
        outputs.append(h_c)
    return torch.cat(outputs, dim=1), state.to(k.dtype)


def glt_parallel_forward(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    r: torch.Tensor,
    W_o_weight: torch.Tensor,
    chunk_size: Optional[int] = None,
    einsum_chunk: Optional[int] = None,
) -> torch.Tensor:
    """
    Full parallel GLT forward pass for training.

    When chunk_size is set (e.g., 32), uses chunked scan to reduce peak VRAM
    from O(L * D^2) to O(chunk_size * D^2). Trades ~10% speed for ~60% less
    memory — critical for T4 training.

    When einsum_chunk is set, the fast einsum scan runs in chunks instead:
    same values, less compute AND less memory (see
    _glt_scan_einsum_chunked_with_state).
    """
    B, L, D = k.shape

    if einsum_chunk is not None and einsum_chunk < L:
        h, _ = _glt_scan_einsum_chunked_with_state(
            k, v, q, gamma, iota, chunk_size=einsum_chunk
        )
    elif chunk_size is not None and chunk_size < L:
        # Chunked path: reduces peak memory
        h, _ = _compute_chunked_outer_product_and_scan(
            k, v, q, gamma, iota, chunk_size=chunk_size
        )
    else:
        # ⚡ Fast exact O(L^2) formulation — see _glt_scan_einsum_with_state.
        # Replaces the Kogge-Stone cat/slice chain whose elementwise +
        # slice_backward work dominated T4 steps (~850 ms at B=24/L=64).
        h, _ = _glt_scan_einsum_with_state(k, v, q, gamma, iota)

    o = r * h
    o = o @ W_o_weight.T
    return o


def glt_parallel_forward_with_state(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    r: torch.Tensor,
    W_o_weight: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = None,
    einsum_chunk: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Parallel GLT forward that ALSO returns the final state.

    Args:
        initial_state: If provided, scan starts from this state [B, D, D]
        chunk_size: If set, use chunked scan to reduce VRAM
        einsum_chunk: If set, run the fast einsum scan in chunks of this
            length — same values, less compute and less memory at long L

    Returns:
        outputs: [B, L, d_model]
        final_state: [B, d_state, d_state]
    """
    B, L, D = k.shape

    if einsum_chunk is not None and einsum_chunk < L:
        h, final_state = _glt_scan_einsum_chunked_with_state(
            k, v, q, gamma, iota, chunk_size=einsum_chunk,
            initial_state=initial_state,
        )
    elif chunk_size is not None and chunk_size < L:
        h, final_state = _compute_chunked_outer_product_and_scan(
            k, v, q, gamma, iota, chunk_size=chunk_size,
            initial_state=initial_state,
        )
    else:
        # ⚡ Fast exact O(L^2) formulation (see _glt_scan_einsum_with_state).
        h, final_state = _glt_scan_einsum_with_state(
            k, v, q, gamma, iota, initial_state=initial_state
        )

    o = r * h
    o = o @ W_o_weight.T

    return o, final_state


def glt_sequential_forward(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    gamma: torch.Tensor,
    iota: torch.Tensor,
    r: torch.Tensor,
    W_o_weight: torch.Tensor,
) -> torch.Tensor:
    """Sequential GLT forward pass (for validation/testing)."""
    B, L, D = k.shape
    d_model = W_o_weight.shape[0]
    device = k.device

    state = torch.zeros(B, D, D, device=device, dtype=k.dtype)
    outputs = []

    for t in range(L):
        # outer: k_t @ v_t^T  [B, D, D]
        k_t = k[:, t, :].unsqueeze(2)    # [B, D, 1]
        v_t = v[:, t, :].unsqueeze(1)    # [B, 1, D]
        outer_t = torch.bmm(k_t, v_t)    # [B, D, D]

        # S_t = gamma_t * S_{t-1} + iota_t * outer_t
        gamma_t = gamma[:, t, :].unsqueeze(2)    # [B, D, 1]
        iota_t = iota[:, t, :].unsqueeze(2)      # [B, D, 1]
        state = gamma_t * state + iota_t * outer_t

        # h_t = S_t @ q_t
        q_t = q[:, t, :].unsqueeze(2)   # [B, D, 1]
        h_t = torch.bmm(state, q_t).squeeze(2)   # [B, D]

        o_t = r[:, t] * h_t
        o_t = F.linear(o_t, W_o_weight)
        outputs.append(o_t.unsqueeze(1))

    return torch.cat(outputs, dim=1)
