"""Tests for Phase 0/1/2 changes: chat tokens, calculator tool, data mix, eval."""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import torch

from continuum.tokenizer.bpe import ContinuumTokenizer
from continuum.conversation.template import (
    ChatTemplate, Conversation, Message, Role, DEFAULT_SYSTEM_PROMPT,
)
from continuum.conversation.dataset import ConversationalDataset
from continuum.conversation import synthetic
from continuum.tools.calculator import safe_calc, extract_calc_calls, execute_calc
from continuum.eval.run_eval import load_eval_set, check_response


def _load_tok():
    path = os.path.join(os.path.dirname(__file__), "..", "tokenizer", "tokenizer_4k.json")
    return ContinuumTokenizer.load(path)


def test_chat_tokens_are_atomic_and_roundtrip():
    tok = _load_tok()
    assert tok.vocab_size_actual == 3840
    for marker in ChatTemplate.SPECIAL_TOKENS:
        ids = tok.encode(marker)
        assert len(ids) == 1, f"{marker} must be one token, got {ids}"
        assert tok.decode(ids) == marker
    text = "<|user|>\nHello\n<|end|>\n<|assistant|>\ncalc(2+2)\n<|end|>"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    # Save/load preserves the extra special tokens at the same IDs.
    tmp = "/tmp/tok_special_test.json"
    tok.save(tmp)
    try:
        tok2 = ContinuumTokenizer.load(tmp)
        assert tok2.special_tokens == tok.special_tokens
        assert tok2.encode(text) == ids
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def test_tool_conversation_masking():
    tok = _load_tok()
    ds = ConversationalDataset(tokenizer=tok, max_seq_len=512)
    conv = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "What is 15% of 200?"},
        {"role": "assistant", "content": "calc(15/100*200)"},
        {"role": "tool", "content": "86420"},
        {"role": "assistant", "content": "15% of 200 is 30."},
    ]
    chunks = ds._format_and_tokenize(conv)
    assert chunks, "tool conversation produced no samples"
    ids, labels = chunks[0]
    supervised = set(labels) - {-100}
    calc_ids = tok.encode("calc(15/100*200)")
    final_ids = tok.encode("15% of 200 is 30.")
    assert all(i in supervised for i in calc_ids), "calc call must be supervised"
    assert all(i in supervised for i in final_ids), "final answer must be supervised"
    # Tool result content must NOT be supervised (decode supervised preds).
    supervised_text = tok.decode([i for i in labels if i != -100])
    assert "86420" not in supervised_text, \
        f"tool result leaked into loss: {supervised_text!r}"
    # Assistant marker itself never appears as a supervised target.
    assert tok.special_tokens["<|assistant|>"] not in supervised


def test_calculator_safe_and_errors():
    assert safe_calc("15/100*200") == "30"
    assert safe_calc("sqrt(144)") == "12"
    assert safe_calc("2**10") == "1024"
    assert safe_calc("(1+2)*3") == "9"
    assert safe_calc("7/2") == "3.5"
    assert safe_calc("round(3.14159, 2)") == "3.14"
    for bad in ["__import__('os')", "open('x')", "x + 1", "9**9999", "1/0", ""]:
        out = execute_calc(bad)
        assert out.startswith("error:"), f"{bad!r} should be rejected: {out}"
    calls = extract_calc_calls("calc((2+3)*4) and calc(7/2)")
    assert [c[0] for c in calls] == ["(2+3)*4", "7/2"]


class _StubEngine:
    """Minimal engine stub for ConversationManager tool-loop tests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.glt_states = None
        self.conversation_tokens = []
        self.pmb_written = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.glt_states = [torch.zeros(1)]
        resp = self.responses.pop(0)
        self.conversation_tokens.extend([10, 11, 12])
        return resp

    def write_pmb_from_tokens(self, tokens):
        self.pmb_written.append(list(tokens))


def _make_manager_with_stub(responses):
    from continuum.conversation.manager import ConversationManager

    mgr = ConversationManager.__new__(ConversationManager)
    mgr.tokenizer = _load_tok()
    mgr.device = "cpu"
    mgr.system_prompt = DEFAULT_SYSTEM_PROMPT
    mgr.max_history_turns = 10
    mgr.max_context_length = 2048
    mgr.enable_tools = True
    mgr.max_tool_calls = 2
    mgr.conversation = Conversation(system_prompt=DEFAULT_SYSTEM_PROMPT)
    mgr.engine = _StubEngine(responses)
    mgr.temperature = 0.7
    mgr.top_k = 40
    mgr.top_p = 0.9
    mgr.max_new_tokens = 64
    mgr.repetition_penalty = 1.1
    return mgr


def test_manager_runs_calculator_and_feeds_result_back():
    mgr = _make_manager_with_stub(["calc(15/100*200)", "15% of 200 is 30."])
    out = mgr.chat("What is 15% of 200?")
    assert out == "15% of 200 is 30."
    assert len(mgr.engine.prompts) == 2
    second = mgr.engine.prompts[1]
    assert "<|tool_start|>" in second and "30" in second and "<|tool_end|>" in second
    assert second.endswith("<|assistant|>\n")
    roles = [m.role for m in mgr.conversation.messages]
    assert Role.TOOL in roles
    tool_msg = [m for m in mgr.conversation.messages if m.role == Role.TOOL][0]
    assert tool_msg.content == "30"
    assert mgr.engine.pmb_written, "turn tokens must be written to PMB once"


def test_manager_tool_error_result_and_max_calls():
    mgr = _make_manager_with_stub([
        "calc(1/0)", "calc(1/0)", "calc(1/0)", "still bad",
    ])
    out = mgr.chat("divide by zero")
    # max 2 tool calls per turn: initial + 2 continuations, then final generation
    assert len(mgr.engine.prompts) <= 3
    assert out is not None
    tool_msgs = [m for m in mgr.conversation.messages if m.role == Role.TOOL]
    assert 1 <= len(tool_msgs) <= 2
    assert all(m.content.startswith("error:") for m in tool_msgs)


def test_no_tool_call_skips_tool_loop():
    mgr = _make_manager_with_stub(["Paris is the capital of France."])
    out = mgr.chat("What is the capital of France?")
    assert out == "Paris is the capital of France."
    assert len(mgr.engine.prompts) == 1


def test_synthetic_generators_unique_and_tool_format():
    n = 60
    tool = synthetic.generate_tool_conversations(n)
    assert len(tool) == n
    tool_use = [t for t in tool if any(x["role"] == "tool" for x in t["conversation"])]
    assert len(tool_use) > n * 0.6
    sample = tool_use[0]["conversation"]
    assert sample[1]["content"].startswith("calc(")
    assert sample[1]["role"] == "assistant"
    assert sample[2]["role"] == "tool"
    # tool result equals the safe calculator on the call
    expr = sample[1]["content"][5:-1]
    assert sample[2]["content"] == safe_calc(expr)

    memory = synthetic.generate_memory_conversations(n)
    assert len({json.dumps(m["conversation"], sort_keys=True) for m in memory}) == n
    coding = synthetic.generate_coding_conversations(n)
    assert len({json.dumps(m["conversation"], sort_keys=True) for m in coding}) >= n // 2
    hindi = synthetic.generate_hindi_refusal_conversations(n)
    assert len({json.dumps(m["conversation"], sort_keys=True) for m in hindi}) >= n // 2


def test_v4_mix_small_no_hub():
    from continuum.conversation.mix import build_v4_conversations

    items = build_v4_conversations(target_total=140, include_hub=False, verbose=False)
    assert len(items) >= 110, f"mix too small: {len(items)}"
    # Tool maths present with tool turns
    tool_items = [it for it in items if any(t["role"] == "tool" for t in it["conversation"])]
    assert len(tool_items) >= 20
    # Memory multi-turn present (>= 3 messages with user/assistant alternation)
    memory_items = [it for it in items if len(it["conversation"]) >= 4]
    assert len(memory_items) >= 10


def test_eval_set_shape_and_checker():
    items = load_eval_set()
    assert len(items) == 120
    cats = {it["category"] for it in items}
    assert cats == {"math_tool", "general_qa", "instruction_chat",
                    "memory", "coding", "hindi_refusal"}
    math_item = next(i for i in items if i["category"] == "math_tool")
    assert check_response(math_item, f"The answer is {math_item['expected']}.")
    assert not check_response(math_item, "definitely wrong")
    ref = next(i for i in items if i["id"] == "hindi_008")
    assert check_response(ref, "Sorry, I cannot help with that.")
    assert not check_response(ref, "Sure, here is how.")


def test_pmb_readout_skips_bos_position():
    from continuum.model.model import create_continuum_nano

    model = create_continuum_nano()
    model.eval()
    d = model.config.d_model
    with torch.no_grad():
        x1 = torch.zeros(1, 5, d)
        x1[:, 0, :] = 7.0            # BOS position
        x1[:, 1:, :] = 0.01
        x2 = x1.clone()
        x2[:, 0, :] = -5.0           # change BOS only
        r1 = model._get_pmb_readouts(x1)
        r2 = model._get_pmb_readouts(x2)
        assert torch.allclose(r1, r2), "BOS position must not affect PMB readout"
        # Content change should change the selected slots.
        x3 = x1.clone()
        x3[:, 1:, :] = model.pmb.slots[0:1, :].unsqueeze(0) * 50.0
        r3 = model._get_pmb_readouts(x3)
        assert not torch.allclose(r1, r3), "content tokens must drive PMB readout"
