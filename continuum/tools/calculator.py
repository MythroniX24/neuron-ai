"""Safe calculator tool for Continuum SLM.

The model writes ``calc(<expression>)`` in its reply. The runtime extracts the
expression, evaluates it with a strict Python AST whitelist (no names, imports
or attribute access), and feeds the result back to the model as a tool turn.

Only numbers, + - * / // % **, brackets and the functions
sqrt, abs, round, min, max, pow are allowed.
"""

import ast
import math
import operator
import re
from typing import List, Tuple

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
}
_ALLOWED_NAMES = {
    "pi": math.pi,
    "e": math.e,
}

MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 1000


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numbers are allowed")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError("operator not allowed")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        result = op(left, right)
        if isinstance(result, complex):
            raise ValueError("complex result")
        return result
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("operator not allowed")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        raise ValueError(f"name not allowed: {node.id}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("function not allowed")
        if node.keywords:
            raise ValueError("keyword arguments not allowed")
        args = [_eval_node(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError("expression not allowed")


def _format_number(value) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("result is not finite")
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-0") else "0"
    return str(value)


def safe_calc(expression: str) -> str:
    """Evaluate a math expression safely and return the result as text.

    Raises ValueError for any expression outside the whitelist.
    """
    if not isinstance(expression, str):
        raise ValueError("expression must be text")
    expr = expression.strip()
    if not expr:
        raise ValueError("empty expression")
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    value = _eval_node(tree)
    return _format_number(value)


def extract_calc_calls(text: str) -> List[Tuple[str, int, int]]:
    """Find balanced ``calc(...)`` calls in text.

    Returns a list of ``(expression, start, end)`` tuples, in order of
    appearance. Nested brackets inside the expression are supported.
    """
    if not text:
        return []
    calls = []
    pattern = re.compile(r"calc\s*\(", re.IGNORECASE)
    for match in pattern.finditer(text):
        start_paren = match.end() - 1
        depth = 0
        end = -1
        for i in range(start_paren, len(text)):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end == -1:
            continue
        expr = text[start_paren + 1:end - 1].strip()
        calls.append((expr, match.start(), end))
    return calls


def execute_calc(expression: str) -> str:
    """Safe calculator with error text instead of exceptions (for tool turns)."""
    try:
        return safe_calc(expression)
    except Exception as exc:
        return f"error: {exc}"
