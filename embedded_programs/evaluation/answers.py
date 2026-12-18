"""Read a model's output as an answer and compare answers: one parser and comparator for every system.

Text baselines state a final answer. Program-of-thought (PoT) baselines write a program that an
external runtime executes outside the forward pass: ``eval`` for arithmetic, pysat for SAT.
"""
from __future__ import annotations

import ast
import re
from decimal import Decimal, InvalidOperation
from typing import Any

_NUMBER_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
)
_WORD_RE = re.compile(r"[a-z]+")
_EXPLICIT_SAT_ANSWER_RE = re.compile(
    r"(?:^|[\s<{,\"'])"
    r"(?:final\s+answer|answer)\s*(?:is|=|:)?\s*"
    r"[\"']?"
    r"(yes|no|satisfiable|unsat|unsatisfiable)"
    r"(?:$|[\s>}\",.!?'])",
    re.IGNORECASE,
)
_ANSWER_TAG_RE = re.compile(
    r"<answer>\s*(yes|no|satisfiable|unsat|unsatisfiable)\s*</answer>",
    re.IGNORECASE,
)
_REL_TOL = Decimal("1e-4")
_ABS_TOL = Decimal("1e-4")


def decimal_number(value: Any) -> Decimal | None:
    """Convert a numeric-looking value into ``Decimal`` without float math."""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def parse_sat_answer(text: str) -> bool | None:
    """Parse a generated SAT answer into ``True`` for yes/SAT or ``False`` for no/UNSAT."""
    lowered = text.strip().lower()
    if not lowered:
        return None
    normalized = lowered.strip(" \t\r\n.!,;:")
    if normalized in {"y", "yes", "satisfiable"}:
        return True
    if normalized in {"n", "no", "unsat", "unsatisfiable", "not satisfiable"}:
        return False
    for pattern in (_ANSWER_TAG_RE, _EXPLICIT_SAT_ANSWER_RE):
        match = pattern.search(text)
        if match:
            answer = match.group(1).lower()
            return answer in {"yes", "satisfiable"}
    if re.search(r"\bnot\s+satisfiable\b", lowered) or re.search(
        r"\bunsatisfiable\b", lowered
    ):
        return False
    words = _WORD_RE.findall(lowered)
    for word in words:
        if word in {"yes", "satisfiable"}:
            return True
        if word in {"no", "unsat", "unsatisfiable"}:
            return False
    return None


def parse_numeric_answer(text: str) -> Decimal | None:
    """Parse the final numeric value from a generated answer."""
    matches = _NUMBER_RE.findall(text or "")
    if not matches:
        return None
    return decimal_number(matches[-1])


def arith_correct(pred: Any, gold: Any) -> bool:
    """Canonical arithmetic comparator: rel/abs ``1e-4`` tolerance.

    Lifted from ``evaluate_hardcoded.py`` / ``evaluate_parallel.py`` so every arith system (in-graph
    and text-emitting) is scored identically — do NOT use the exact ``numeric_equal`` for
    headline numbers, or the in-graph and frontier accuracies are not comparable."""
    a, b = decimal_number(pred), decimal_number(gold)
    if a is None or b is None:
        return False
    if a == b:
        return True
    return abs(a - b) <= max(_ABS_TOL, abs(b) * _REL_TOL)


# ---- program-of-thought: the program format and its external executors ----

PROGRAM_OPEN, PROGRAM_CLOSE = "<PROGRAM>", "</PROGRAM>"
_EXPR_RE = re.compile(r"answer\s*=\s*([^\n]+)")
_ARITH_CHARSET = set("0123456789.+-*/() eE")   # arithmetic only -> eval cannot reach names/builtins

ARITH_POT_INSTRUCTION = (
    "Write a single arithmetic expression that computes the final answer, as "
    "`answer = <expression>` inside <PROGRAM></PROGRAM> tags."
)
SAT_POT_INSTRUCTION = (
    "Write the conditions as a CNF clause list `clauses = [[...]]` (DIMACS integer literals, one inner "
    "list per clause) with `n_vars = <count>`, inside <PROGRAM></PROGRAM> tags."
)


def execute_arith(text: str | None) -> Decimal | None:
    """Eval the ``answer = <expr>`` line in a sandbox (no builtins, arithmetic charset only)."""
    m = _EXPR_RE.search(text or "")
    if not m:
        return None
    expr = m.group(1).strip().replace(PROGRAM_CLOSE, "").strip().rstrip(".")
    if not expr or any(c not in _ARITH_CHARSET for c in expr):
        return None
    try:
        value = eval(compile(expr, "<pal>", "eval"), {"__builtins__": {}}, {})  # noqa: S307 - sandboxed charset
        return Decimal(str(value))
    except (ArithmeticError, ValueError, SyntaxError, TypeError, InvalidOperation):
        return None


def _extract_bracketed(text: str, var: str) -> str | None:
    """Extract a balanced ``var = [ ... ]`` list, tolerating multi-line layout and ``#`` comments
    (a real interpreter accepts these; the model emits them for the larger CNFs)."""
    m = re.search(rf"{var}\s*=\s*\[", text)
    if not m:
        return None
    start = m.end() - 1  # the opening '['
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "[":
            depth += 1
        elif text[j] == "]":
            depth -= 1
            if depth == 0:
                return re.sub(r"#[^\n]*", "", text[start:j + 1])  # strip line comments
    return None


def execute_sat(text: str | None) -> bool | None:
    """Parse the ``clauses = [...]`` list (multi-line layout and comments tolerated, as a real
    interpreter would) and decide it with pysat (external SAT solver)."""
    block = _extract_bracketed(text or "", "clauses")
    if block is None:
        return None
    try:
        clauses = ast.literal_eval(block)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(clauses, list) or not clauses:
        return None
    try:
        from pysat.solvers import Glucose3

        solver = Glucose3()
        for clause in clauses:
            solver.add_clause([int(x) for x in clause])
        result = solver.solve()
        solver.delete()
        return bool(result)
    except Exception:  # noqa: BLE001 - malformed program -> unscored (counts as wrong)
        return None
