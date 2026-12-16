"""
Specialized Training Losses for Continuum SLM (Section 18).

Four loss components:
1. Next-token cross-entropy (primary)
2. ADL ponder cost (annealed) — penalizes excessive looping
3. Gated Shard FFN sparsity regularizer — pushes gates toward 0 or 1
4. Memory-only prediction auxiliary loss — forces PMB to be genuinely useful
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class ContinuumLoss(nn.Module):
    """
    Combined training loss for Continuum.

    total_loss = ce_loss
               + ponder_weight * ponder_cost
               + sparsity_weight * sparsity_loss
               + memory_weight * memory_aux_loss

    Weights are annealed during training according to the architecture's
    staged curriculum (Section 18).
    """

    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int = 0,
        ponder_weight: float = 0.01,
        sparsity_weight: float = 0.001,
        memory_weight: float = 0.1,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id

        # Current loss weights (may be annealed during training)
        self.ponder_weight = ponder_weight
        self.sparsity_weight = sparsity_weight
        self.memory_weight = memory_weight

        # Base cross-entropy. ⚡ QUALITY FIX: label_smoothing was 0.1.
        # That pushes 10% of the probability mass onto random tokens out of
        # the 3834-token vocabulary. For a small model trained from scratch on
        # ~60K examples this caps confidence and slows learning of exact
        # answers. It also made the training objective differ from the plain
        # CE used by validate() to pick the best checkpoint. GPT-3/Llama train
        # with no label smoothing; keep it configurable but default to 0.0.
        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=-100, label_smoothing=label_smoothing
        )
        self._pad_token_id = pad_token_id

        # ⚡ Phase 5: Pre-allocated zero tensors (avoid GPU sync on every step)
        self._zero = None
        self._device_hint = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ponder_cost: torch.Tensor,
        ffn_gates: Optional[torch.Tensor] = None,
        memory_logits: Optional[torch.Tensor] = None,
        memory_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            logits: [B, seq_len, vocab_size] — model predictions
            targets: [B, seq_len] — ground truth token IDs
            ponder_cost: scalar — ADL ponder cost
            ffn_gates: [B, seq_len, K, n_layers] — per-shard gate values
            memory_logits: [B, seq_len, vocab_size] — PMB-only predictions
            memory_targets: [B, seq_len] — targets for memory aux loss

        Returns:
            Dict with 'total', 'ce', 'ponder', 'sparsity', 'memory' losses
        """
        B, L, V = logits.shape

        # ⚡ FIX: a batch can contain NO supervised token at all. The trainer's
        # sequence-length curriculum truncates each sample to [:L], which can
        # cut the assistant answer away completely (short L, long user turn).
        # nn.CrossEntropyLoss returns NaN when every target is ignore_index,
        # so the whole step was discarded as "NaN/Inf loss" and a first epoch
        # could train on nothing at all. Return a graph-connected zero instead:
        # backward still works, the step is simply a no-op.
        # ⚡ SPEED: build the supervised mask once and reuse its count. The old
        # code ran torch.any(targets != -100) here AND (targets != -100).sum()
        # at the end — two GPU syncs and two mask builds per micro-step.
        sup_mask = targets != -100
        n_supervised = int(sup_mask.sum())
        if n_supervised == 0:
            zero = logits.sum() * 0.0
            return {
                "total": zero,
                "ce": zero.detach(),
                "ponder": zero.detach(),
                "sparsity": zero.detach(),
                "memory": zero.detach(),
                "n_supervised": 0,
            }

        # 1. Next-token cross-entropy (primary signal)
        ce = self.ce_loss(
            logits.reshape(B * L, V),
            targets.reshape(B * L),
        )

        # 2. ADL ponder cost (already scaled in model output)
        ponder = ponder_cost

        # 3. Gated Shard FFN sparsity regularizer
        # Push gate values toward 0 or 1: minimize g*(1-g)
        # ⚡ Phase 5: Reuse pre-allocated zero tensor (avoids GPU sync)
        if self._zero is None or self._device_hint != logits.device:
            self._zero = torch.tensor(0.0, device=logits.device)
            self._device_hint = logits.device
        sparsity = self._zero if ffn_gates is None else (ffn_gates * (1 - ffn_gates)).mean()

        # 4. Memory-only prediction auxiliary loss
        memory = self._zero
        if memory_logits is not None and memory_targets is not None:
            memory = self.ce_loss(
                memory_logits.reshape(B * L, V),
                memory_targets.reshape(B * L),
            )

        # Combine
        total = (
            ce
            + self.ponder_weight * ponder
            + self.sparsity_weight * sparsity
            + self.memory_weight * memory
        )

        return {
            "total": total,
            "ce": ce,
            "ponder": ponder,
            "sparsity": sparsity,
            "memory": memory,
            "n_supervised": n_supervised,
        }

    def anneal_weights(self, step: int, total_steps: int):
        """
        Anneal loss weights according to training curriculum.

        - Ponder cost: starts near 0, ramps up to full weight
        - Sparsity: constant
        - Memory: starts at 0, ramps up after model has basic language
        """
        progress = min(step / max(total_steps, 1), 1.0)

        # Ponder cost: ramp from 0 to full over first 30% of training
        ponder_ramp = min(progress / 0.3, 1.0) if progress < 0.3 else 1.0
        self.ponder_weight = 0.01 * ponder_ramp

        # Memory aux: ramp from 0 to full over 20-50% of training
        if progress < 0.2:
            self.memory_weight = 0.0
        elif progress < 0.5:
            memory_ramp = (progress - 0.2) / 0.3
            self.memory_weight = 0.1 * memory_ramp
        else:
            self.memory_weight = 0.1


class SparsityMonitor:
    """Track FFN gate sparsity during training for monitoring (Section 18)."""

    def __init__(self):
        self.gate_values = []

    def update(self, gates: torch.Tensor):
        """Record gate values from a forward pass."""
        self.gate_values.append(gates.detach().mean().item())

    def get_stats(self) -> Dict[str, float]:
        """Return sparsity statistics."""
        if not self.gate_values:
            return {"mean_gate": 0.0, "sparsity_ratio": 0.0}

        values = torch.tensor(self.gate_values)
        # Fraction of gates that are close to 0 or 1 (within 0.1)
        sparsity_ratio = ((values < 0.1) | (values > 0.9)).float().mean().item()
        return {
            "mean_gate": values.mean().item(),
            "sparsity_ratio": sparsity_ratio,
        }

    def reset(self):
        self.gate_values = []
