"""Dataset v4 mix builder for the 100M training run.

Bucket shares (of target_total conversations):

    25% maths + calculator tool  (synthetic tool data + GSM8K/MetaMathQA)
    20% general Q&A              (Alpaca + Dolly + Tulu subset)
    20% instruction / chat       (OpenOrca + UltraChat)
    15% multi-turn memory        (synthetic name/city/favourite dialogs)
    10% coding basics            (CodeAlpaca + synthetic fallback)
     5% Hindi/Hinglish + refusal (synthetic)
     5% simple facts             (question-like hub rows + curated facts)

Every hub source is best-effort: a failed download is skipped and the bucket
is filled from the other sources or synthetic data, so the mix always builds.
"""

import hashlib
import random
import re
import unicodedata
from typing import Dict, List, Optional

from continuum.conversation import synthetic
from continuum.tools.calculator import execute_calc, extract_calc_calls

BUCKETS = [
    ("tool_math", 0.25),
    ("general", 0.20),
    ("instruction", 0.20),
    ("memory", 0.15),
    ("coding", 0.10),
    ("hindi_refusal", 0.05),
    ("facts", 0.05),
]


def _canonical_text(text: str) -> str:
    """Case/punctuation/space-insensitive text for duplicate detection.

    Keeps letters, numbers, combining marks (Devanagari matras) and math
    operators, so '2+2' and '22' stay different while 'Hello!' and 'hello.'
    collapse to the same key.
    """
    norm = unicodedata.normalize("NFKC", str(text or "")).lower()
    chars = []
    for ch in norm:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N", "M") or ch.isspace() or ch in "+-*/%=<>^":
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def _key(conv: List[Dict]) -> str:
    parts = []
    for turn in conv:
        role = str(turn.get("role", "")).strip().lower()
        parts.append(role + ":" + _canonical_text(turn.get("content", "")))
    return hashlib.sha1("\n".join(parts).encode("utf-8", "ignore")).hexdigest()


_JUNK_MARKERS = (
    "lorem ipsum", "[insert", "your answer here", "placeholder text",
    "<html", "<script", "</div>", "<body",
)
_REPEATED_WORD = re.compile(r"\b(\w+)(?:\s+\1){11,}\b")


def _clean(conv: List[Dict], max_total_chars: int = 2000,
           max_answer_chars: int = 1400) -> Optional[List[Dict]]:
    """Drop malformed, unsafe, duplicate-like or low-value conversations.

    Tool turns are accepted only when they match the calculator result for the
    preceding assistant calc(...) call, so unverifiable tool traces never enter
    training. These filters improve reply quality without changing the mix.
    """
    out = []
    total = 0
    has_user = False
    has_assistant = False
    for turn in conv:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role not in ("system", "user", "assistant", "tool") or not content:
            return None
        # Control characters (except newline/tab) are never useful training text.
        if any((ord(ch) < 9) or (13 < ord(ch) < 32) for ch in content):
            return None
        low = content.lower()
        if any(marker in low for marker in _JUNK_MARKERS):
            return None
        if role == "tool":
            if not out or out[-1]["role"] != "assistant":
                return None
            calls = extract_calc_calls(out[-1]["content"])
            if not calls or content != execute_calc(calls[-1][0]):
                return None
        if role == "assistant":
            has_assistant = True
            if len(content) < 2:
                return None
            prev_user = next((t["content"] for t in reversed(out)
                              if t["role"] == "user"), None)
            if prev_user is not None and _canonical_text(content) == _canonical_text(prev_user):
                return None  # answer just parrots the question
            if _REPEATED_WORD.search(low):
                return None  # degenerate loop
            words = low.split()
            if len(words) >= 30 and len(set(words)) / len(words) < 0.18:
                return None  # low-diversity / repetitive output
        if role == "user":
            has_user = True
        if role == "assistant" and len(content) > max_answer_chars:
            return None
        total += len(content)
        if total > max_total_chars:
            return None
        out.append({"role": role, "content": content})
    if len(out) < 2 or not has_user or not has_assistant:
        return None
    return out


def _bucket_counts(target_total: int) -> Dict[str, int]:
    counts = {}
    used = 0
    for name, share in BUCKETS[:-1]:
        n = int(round(target_total * share))
        counts[name] = n
        used += n
    counts[BUCKETS[-1][0]] = max(0, target_total - used)
    return counts


def _take(pool: List[Dict], count: int, seen: set, max_scan: Optional[int] = None) -> List[Dict]:
    """Take up to `count` unique conversations from pool (no replacement)."""
    out = []
    if count <= 0 or not pool:
        return out
    if max_scan is None:
        max_scan = len(pool)
    scanned = 0
    while pool and len(out) < count and scanned < max_scan:
        item = pool.pop()
        scanned += 1
        conv = item.get("conversation", item) if isinstance(item, dict) else item
        conv = _clean(conv)
        if not conv:
            continue
        key = _key(conv)
        if key in seen:
            continue
        seen.add(key)
        out.append({"conversation": conv})
    return out


def _is_question_like(item: Dict) -> bool:
    conv = item.get("conversation", [])
    if not conv:
        return False
    text = str(conv[0].get("content", "")).strip().lower()
    return text.startswith(("what ", "who ", "where ", "when ", "why ", "how ", "which "))


def build_v4_conversations(
    target_total: int = 300000,
    seed: int = 1234,
    include_hub: bool = True,
    verbose: bool = True,
) -> List[Dict]:
    """Build the mixed v4 conversation list (not tokenized yet)."""
    counts = _bucket_counts(target_total)
    seen = set()
    result: List[Dict] = []

    def log(msg):
        if verbose:
            print(msg, flush=True)

    hub_general: List[Dict] = []
    hub_instr: List[Dict] = []
    hub_math: List[Dict] = []
    hub_code: List[Dict] = []
    hub_facts: List[Dict] = []

    if include_hub:
        from continuum.conversation import dataset as D

        need_general = counts["general"] + counts["facts"]
        for name, loader in (("Alpaca", lambda: D.get_alpaca_data(None)),
                             ("Dolly", lambda: D.get_dolly_data(None))):
            try:
                items = loader()
                hub_general.extend(items)
                log(f"   [{name}] {len(items)} conversations")
            except Exception as e:
                log(f"   [{name}] skipped ({type(e).__name__}: {e})")

        if len(hub_general) < need_general:
            try:
                items = D.get_tulu_data(max(0, need_general - len(hub_general)))
                hub_general.extend(items)
                log(f"   [Tulu] {len(items)} conversations")
            except Exception as e:
                log(f"   [Tulu] skipped ({type(e).__name__}: {e})")

        try:
            items = D.get_openorca_data(max(1000, counts["instruction"] // 2))
            hub_instr.extend(items)
            log(f"   [OpenOrca] {len(items)} conversations")
        except Exception as e:
            log(f"   [OpenOrca] skipped ({type(e).__name__}: {e})")
        try:
            items = D.get_ultrachat_data(max(1000, counts["instruction"] // 2))
            hub_instr.extend(items)
            log(f"   [UltraChat] {len(items)} conversations")
        except Exception as e:
            log(f"   [UltraChat] skipped ({type(e).__name__}: {e})")
        try:
            items = D.get_gsm8k_data(max(500, counts["tool_math"] // 6))
            hub_math.extend(items)
            log(f"   [GSM8K] {len(items)} conversations")
        except Exception as e:
            log(f"   [GSM8K] skipped ({type(e).__name__}: {e})")
        try:
            items = D.get_metamath_data(max(500, counts["tool_math"] // 6))
            hub_math.extend(items)
            log(f"   [MetaMathQA] {len(items)} conversations")
        except Exception as e:
            log(f"   [MetaMathQA] skipped ({type(e).__name__}: {e})")
        try:
            items = D.get_codealpaca_data(counts["coding"])
            hub_code.extend(items)
            log(f"   [CodeAlpaca] {len(items)} conversations")
        except Exception as e:
            log(f"   [CodeAlpaca] skipped ({type(e).__name__}: {e})")

        # Fact-like rows come from the general pool.
        rng_f = random.Random(seed + 17)
        rng_f.shuffle(hub_general)
        fact_pool = [it for it in hub_general if _is_question_like(it)]
        hub_facts.extend(fact_pool[:max(0, counts["facts"] * 3)])
        hub_general = [it for it in hub_general if not _is_question_like(it)] + fact_pool[max(0, counts["facts"] * 3):]
        random.Random(seed + 3).shuffle(hub_general)
        random.Random(seed + 5).shuffle(hub_instr)
        random.Random(seed + 7).shuffle(hub_math)
        random.Random(seed + 11).shuffle(hub_code)

    # ---- 1. Tool maths (25%) ----
    hub_tool_n = min(counts["tool_math"] // 4, len(hub_math))
    math_part = _take(hub_math, hub_tool_n, seen)
    synth_tool_n = counts["tool_math"] - len(math_part)
    synthetic_part = synthetic.generate_tool_conversations(synth_tool_n, seed=seed)
    seen_synth = set()
    for item in synthetic_part:
        key = _key(item["conversation"])
        if key in seen or key in seen_synth:
            continue
        seen_synth.add(key)
        seen.add(key)
        math_part.append(item)
    result.extend(math_part)
    log(f"   tool_math: {len(math_part)} (hub {hub_tool_n}, synthetic {len(math_part) - hub_tool_n})")

    # ---- 2. General Q&A (20%) ----
    general_part = _take(hub_general, counts["general"], seen)
    if len(general_part) < counts["general"]:
        need = counts["general"] - len(general_part)
        for item in synthetic.generate_general_conversations(need, seed=seed + 11):
            key = _key(item["conversation"])
            if key in seen:
                continue
            seen.add(key)
            general_part.append(item)
    result.extend(general_part)
    log(f"   general: {len(general_part)}")

    # ---- 3. Instruction / chat (20%) ----
    instr_part = _take(hub_instr, counts["instruction"], seen)
    if len(instr_part) < counts["instruction"]:
        instr_part.extend(_take(hub_general, counts["instruction"] - len(instr_part), seen))
    if len(instr_part) < counts["instruction"]:
        need = counts["instruction"] - len(instr_part)
        for item in synthetic.generate_general_conversations(need, seed=seed + 23):
            key = _key(item["conversation"])
            if key in seen:
                continue
            seen.add(key)
            instr_part.append(item)
    result.extend(instr_part)
    log(f"   instruction: {len(instr_part)}")

    # ---- 4. Multi-turn memory (15%) ----
    memory_part = []
    for item in synthetic.generate_memory_conversations(counts["memory"], seed=seed + 101):
        key = _key(item["conversation"])
        if key in seen:
            continue
        seen.add(key)
        memory_part.append(item)
    result.extend(memory_part)
    log(f"   memory: {len(memory_part)}")

    # ---- 5. Coding (10%) ----
    coding_part = _take(hub_code, counts["coding"], seen)
    if len(coding_part) < counts["coding"]:
        need = counts["coding"] - len(coding_part)
        coding_part.extend(synthetic.generate_coding_conversations(need, seed=seed + 202))
    result.extend(coding_part)
    log(f"   coding: {len(coding_part)}")

    # ---- 6. Hindi / Hinglish + refusal (5%) ----
    hindi_part = []
    for item in synthetic.generate_hindi_refusal_conversations(counts["hindi_refusal"], seed=seed + 303):
        key = _key(item["conversation"])
        if key in seen:
            continue
        seen.add(key)
        hindi_part.append(item)
    result.extend(hindi_part)
    log(f"   hindi_refusal: {len(hindi_part)}")

    # ---- 7. Facts (5%) ----
    facts_part = _take(hub_facts, counts["facts"], seen)
    if len(facts_part) < counts["facts"]:
        need = counts["facts"] - len(facts_part)
        for item in synthetic.generate_fact_conversations(need, seed=seed + 404):
            key = _key(item["conversation"])
            if key in seen:
                continue
            seen.add(key)
            facts_part.append(item)
    result.extend(facts_part)
    log(f"   facts: {len(facts_part)}")

    log(f"   TOTAL v4 mix: {len(result)} conversations")
    return result
