"""Regression tests for the training speed and reply-quality optimizations."""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import torch

from continuum.conversation import synthetic
from continuum.conversation.mix import _clean, _key
from continuum.inference.engine import _compile_fast_sample
from continuum.model.model import create_continuum_nano
from continuum.training.losses import ContinuumLoss
from continuum.training.trainer import ContinuumTrainer


def test_padding_is_masked_from_pmb_and_real_logits():
    torch.manual_seed(0)
    model = create_continuum_nano(vocab_size=3840)
    model.eval()
    real = torch.randint(3, 3839, (2, 24))
    padded = torch.cat([real, torch.zeros(2, 8, dtype=torch.long)], dim=1)
    with torch.no_grad():
        o_real = model.forward_parallel(real, core_max_loops=1)
        o_pad = model.forward_parallel(padded, core_max_loops=1)
    assert torch.allclose(o_real["pmb_readouts"], o_pad["pmb_readouts"], atol=1e-5)
    assert torch.allclose(o_real["logits"], o_pad["logits"][:, :24], atol=2e-4)


def test_no_unused_parameters_on_fast_and_adl_paths():
    model = create_continuum_nano(vocab_size=3840)
    model.train()
    ids = torch.randint(3, 3839, (1, 8))
    for loops in (1, None):
        model.zero_grad(set_to_none=True)
        out = model.forward_parallel(ids, core_max_loops=loops)
        (out["logits"].float().sum() + out["ponder_cost"]).backward()
        unused = [n for n, p in model.named_parameters() if p.grad is None]
        assert not unused, unused


def test_all_ignore_loss_is_finite_zero_with_zero_grads():
    loss_fn = ContinuumLoss(vocab_size=3840)
    logits = torch.randn(2, 5, 3840, requires_grad=True)
    targets = torch.full((2, 5), -100)
    result = loss_fn(logits, targets, torch.tensor(0.0))
    assert result["total"].item() == 0.0
    assert result["n_supervised"].item() == 0
    result["total"].backward()
    assert logits.grad is not None and logits.grad.abs().sum().item() == 0.0


def test_train_step_aligns_length_and_skips_empty_on_host():
    with tempfile.TemporaryDirectory() as tmpdir:
        model = create_continuum_nano(vocab_size=3840)
        trainer = ContinuumTrainer(
            model, learning_rate=1e-4, checkpoint_dir=tmpdir, device="cpu",
            use_amp=False, use_parallel_forward=True, seq_len_align=32,
        )
        seen = []
        orig = model.forward_parallel

        def spy(ids, *args, **kwargs):
            seen.append(tuple(ids.shape))
            return orig(ids, *args, **kwargs)

        model.forward_parallel = spy
        trainer.raw_model.forward_parallel = spy
        ids = torch.randint(3, 3839, (2, 20))
        batch = {"input_ids": ids, "labels": ids.clone()}
        micro = trainer.train_step(
            batch, seq_len_curriculum=64, accumulation_step=1,
            total_accumulation_steps=2, return_loss=False,
        )
        step = trainer.train_step(
            batch, seq_len_curriculum=64, accumulation_step=2,
            total_accumulation_steps=2, return_loss=True,
        )
        assert seen[-1] == (2, 32)
        assert micro["loss"] == 0.0
        assert math.isfinite(step["loss"]) and step["loss"] > 0.0

        empty = {
            "input_ids": torch.randint(3, 3839, (2, 8)),
            "labels": torch.full((2, 8), -100),
        }
        before = len(seen)
        skipped = trainer.train_step(
            empty, seq_len_curriculum=16, accumulation_step=1,
            total_accumulation_steps=1,
        )
        assert skipped.get("empty_batch") == 1.0
        assert len(seen) == before, "empty batch must be skipped before forward"


def test_clean_rejects_bad_tool_trace_and_canonical_dedupes():
    good = [
        {"role": "user", "content": "What is 2 + 3?"},
        {"role": "assistant", "content": "calc(2+3)"},
        {"role": "tool", "content": "5"},
        {"role": "assistant", "content": "The answer is 5."},
    ]
    assert _clean(good) is not None
    bad = [dict(t) for t in good]
    bad[2]["content"] = "6"  # result contradicts the calculator
    assert _clean(bad) is None

    a = [{"role": "user", "content": "Hello!"},
         {"role": "assistant", "content": "Hi there."}]
    b = [{"role": "user", "content": " hello "},
         {"role": "assistant", "content": "Hi there"}]
    assert _key(a) == _key(b)
    alone = [{"role": "user", "content": "Hello"},
             {"role": "assistant", "content": "Hello"}]
    assert _clean(alone) is None  # answer just repeats the question


def test_synthetic_new_kinds_and_hindi_uniqueness():
    tools = synthetic.generate_tool_conversations(200, seed=1)
    assert all(_clean(t["conversation"]) is not None for t in tools)
    assert any("discount" in t["conversation"][0]["content"] for t in tools)
    assert any("km per hour" in t["conversation"][0]["content"] for t in tools)

    memory = synthetic.generate_memory_conversations(80, seed=2)
    assert any(t["conversation"][-2]["content"] == "What is my lucky number?"
               for t in memory)

    hindi = synthetic.generate_hindi_refusal_conversations(2000, seed=3)
    assert len({_key(t["conversation"]) for t in hindi}) >= 1600
    assert all("(sawal" not in t["conversation"][0]["content"] for t in hindi)


def test_greedy_temperature_zero_picks_argmax():
    sample = _compile_fast_sample("cpu", enabled=False)
    logits = torch.tensor([[0.1, 2.0, -1.0, 0.5], [3.0, 0.0, 1.0, 2.0]])
    out = sample(logits, temperature=0.0, top_k=0, top_p=1.0, vocab_size=4)
    assert out.flatten().tolist() == [1, 0]
