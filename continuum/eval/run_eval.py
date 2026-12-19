"""Fixed eval runner for the Continuum 100M model.

Loads continuum/eval/eval_set.json (120 questions across maths-tool, general
QA, chat, multi-turn memory, coding, Hindi/refusal), runs each item through
ConversationManager, and reports accuracy by category plus the wrong items.

Usage:
    python -m continuum.eval.run_eval --checkpoint path/to/model.pt \
        --tokenizer path/to/tokenizer_4k.json
"""

import argparse
import json
import os
import re
from typing import Dict, List, Optional

DEFAULT_EVAL_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")


def load_eval_set(path: Optional[str] = None) -> List[Dict]:
    path = path or DEFAULT_EVAL_PATH
    with open(path, "r") as f:
        data = json.load(f)
    return data["items"] if isinstance(data, dict) else data


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def check_response(item: Dict, response: str) -> bool:
    text = _normalize(response)
    match = item.get("match", "contains")
    if match == "any":
        keywords = item.get("keywords") or [item.get("expected", "")]
        return any(_normalize(k) in text for k in keywords if k)
    if match == "number":
        expected = _normalize(str(item.get("expected", "")))
        if not expected:
            return False
        return re.search(r"(?<![\d.])" + re.escape(expected) + r"(?![\d.])", text) is not None
    return _normalize(str(item.get("expected", ""))) in text


def run_eval(
    model,
    tokenizer,
    eval_path: Optional[str] = None,
    device: str = "cpu",
    max_new_tokens: int = 96,
    limit: Optional[int] = None,
    quantize: bool = False,
    use_compile: bool = False,
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """Run the fixed eval set and return a summary dict."""
    from continuum.conversation.manager import ConversationManager

    items = load_eval_set(eval_path)
    if limit:
        items = items[:limit]

    manager = ConversationManager(
        model=model, tokenizer=tokenizer, device=device,
        quantize=quantize, use_compile=use_compile, enable_tools=True,
    )

    results = []
    for item in items:
        manager.new_conversation()
        response = ""
        try:
            for turn in item["turns"]:
                response = manager.chat(
                    turn, max_new_tokens=max_new_tokens,
                    temperature=0.3, top_k=20, top_p=0.9,
                )
        except Exception as exc:
            response = f"<error: {type(exc).__name__}: {exc}>"
        passed = check_response(item, response)
        results.append({
            "id": item["id"], "category": item["category"],
            "prompt": item["turns"], "expected": item.get("expected"),
            "response": response, "passed": passed,
        })
        if verbose:
            mark = "PASS" if passed else "FAIL"
            print(f"   [{mark}] {item['id']} ({item['category']})", flush=True)

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_category: Dict[str, Dict] = {}
    for r in results:
        c = by_category.setdefault(r["category"], {"total": 0, "passed": 0})
        c["total"] += 1
        c["passed"] += 1 if r["passed"] else 0
    for c in by_category.values():
        c["accuracy"] = c["passed"] / max(c["total"], 1)

    summary = {
        "total": total,
        "passed": passed,
        "accuracy": passed / max(total, 1),
        "by_category": by_category,
        "wrong": [
            {"id": r["id"], "category": r["category"], "prompt": r["prompt"],
             "expected": r["expected"], "response": r["response"][:300]}
            for r in results if not r["passed"]
        ],
        "results": results,
    }

    if save_path:
        with open(save_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\nEval: {passed}/{total} = {summary['accuracy'] * 100:.1f}%")
        for cat, c in sorted(by_category.items()):
            print(f"   {cat}: {c['passed']}/{c['total']} ({c['accuracy'] * 100:.0f}%)")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Continuum fixed eval set")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save", default=None)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    import torch
    from continuum.model.model import ContinuumModel
    from continuum.tokenizer.bpe import ContinuumTokenizer

    tokenizer = ContinuumTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    model = ContinuumModel(config)
    model.load_state_dict(ckpt["model_state_dict"])

    summary = run_eval(
        model, tokenizer, device=args.device,
        max_new_tokens=args.max_new_tokens, limit=args.limit,
        quantize=not args.no_quantize, save_path=args.save,
    )
    print("\nWrong items:", len(summary["wrong"]))


if __name__ == "__main__":
    main()
