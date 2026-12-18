"""Renderers for the Qwen SAT CoT experiment.

* :func:`render_sat_program` turns a record's **canonical** CNF (the top-level
  ``clauses`` field, variables already numbered ``1..V`` in first-appearance
  order) into the textual program the LM is supervised to emit.
* :func:`render_sat_coord_program` renders the **coordinate** grammar: each
  literal is the variable's semantic atom signature ``x(i,j,k)`` (from the
  record's ``raw.readable``) rather than a pre-assigned number. The interpreter
  does first-appearance numbering, so the LM never has to maintain a global
  symbol table across long problems — the binding bottleneck on large problems.
* :func:`sat_problem_text` rebuilds the natural-language SAT problem from the
  record's ``raw`` fields (scenario, variable mapping, numbered conditions,
  question). It is **raw natural language only** — no structural metadata such
  as the encoded CNF's variable count is disclosed to the model (that count is a
  property of the answer-key encoding, not the stated problem).
"""
from __future__ import annotations

import re
from typing import Any

SAT_PROGRAM_OPEN = "<SAT_PROGRAM>"
SAT_PROGRAM_CLOSE = "</SAT_PROGRAM>"

# Fixed coordinate arity emitted per atom. SATBench variables are 1-3D
# (``x(i)`` / ``x(i,j)`` / ``x(i,j,k)``); we always emit COORD_W coords, exactly as
# stated in the text (0-based), padding absent axes with 0. Negation is a leading
# ``-``; the byte FSM tracks the sign separately from the value, so ``-0`` is a
# faithful (value 0, negative) literal — no 1-based offset needed.
COORD_W = 3
_ATOM_RE = re.compile(r"(¬?)\s*x\(([^)]*)\)")  # ¬?x(c0, c1, ...)


def render_sat_program(record: dict[str, Any]) -> str:
    """Render the canonical CNF as ``<SAT_PROGRAM> CLAUSE ... </SAT_PROGRAM>``."""
    clauses = record.get("clauses") or []
    lines = [SAT_PROGRAM_OPEN]
    for clause in clauses:
        lits = [int(lit) for lit in clause if int(lit) != 0]
        lines.append("CLAUSE " + " ".join(str(lit) for lit in lits))
    lines.append(SAT_PROGRAM_CLOSE)
    return "\n".join(lines)


def parse_readable_atoms(readable: str) -> list[list[tuple[int, tuple[int, ...]]]]:
    """``raw.readable`` -> list of clauses; each clause a list of ``(sign, coords)``.

    ``readable`` looks like ``(¬x(0, 2, 1) ∨ x(0, 0, 0)) ∧ (...) ∧ ...``. Offline
    target-building only (never the inference path): the in-graph interpreter parses
    the LM's generated coords with byte ops. Atoms are returned in clause/literal
    order, which is exactly first-appearance (canonical) variable order.
    """
    clauses: list[list[tuple[int, tuple[int, ...]]]] = []
    for part in readable.split("∧"):  # ∧
        part = part.strip()
        if not part:
            continue
        atoms: list[tuple[int, tuple[int, ...]]] = []
        for m in _ATOM_RE.finditer(part):
            sign = -1 if m.group(1) == "¬" else 1
            coords = tuple(int(c.strip()) for c in m.group(2).split(",") if c.strip() != "")
            atoms.append((sign, coords))
        if atoms:
            clauses.append(atoms)
    return clauses


def _fmt_atom(sign: int, coords: tuple[int, ...]) -> str:
    """``(sign, 0-based coords)`` -> ``[-]c0.c1.c2`` (0-based, 0-padded to COORD_W)."""
    vals = list(coords[:COORD_W]) + [0] * (COORD_W - len(coords))
    body = ".".join(str(v) for v in vals)
    return ("-" + body) if sign < 0 else body


def render_sat_coord_program(record: dict[str, Any]) -> str:
    """Render the coordinate-grammar program from ``record['raw']['readable']``."""
    readable = str((record.get("raw") or {}).get("readable", ""))
    lines = [SAT_PROGRAM_OPEN]
    for clause in parse_readable_atoms(readable):
        lines.append("CLAUSE " + " ".join(_fmt_atom(s, c) for s, c in clause))
    lines.append(SAT_PROGRAM_CLOSE)
    return "\n".join(lines)


def condition_count(record: dict[str, Any]) -> int:
    """Number of stated NL conditions — a prompt-visible measure of problem length
    (one condition per CNF clause). Used for answer-key-free eval bucketing: it never
    touches the gold ``clauses`` field, only the text the model is shown."""
    return len((record.get("raw") or {}).get("conditions") or [])


def length_bucket(record: dict[str, Any]) -> str:
    """Bucket a problem by prompt-visible length (condition count): ``short`` <=12,
    ``medium`` 13-35, ``long`` >=36. The ``long`` slice (>=36 conditions) is a clean
    proxy for the hard slice — it captures ~all problems with many active variables —
    without reading the gold CNF."""
    n = condition_count(record)
    return "short" if n <= 12 else "medium" if n <= 35 else "long"


def sat_problem_text(record: dict[str, Any]) -> str:
    """Rebuild the natural-language SAT problem from ``raw`` fields."""
    raw = record.get("raw") or {}
    scenario = str(raw.get("scenario", "")).strip()
    variable_mapping = str(raw.get("variable_mapping", "")).strip()
    conditions = [str(c).strip() for c in (raw.get("conditions") or [])]
    question = str(raw.get("question", "")).strip()

    parts: list[str] = []
    if scenario:
        parts.append(scenario)
    if variable_mapping:
        parts.append(variable_mapping)
    if conditions:
        parts.append("Conditions:\n" + "\n".join(conditions))
    if question:
        parts.append(f"Question: {question}")
    return "\n\n".join(parts)


__all__ = [
    "render_sat_program",
    "render_sat_coord_program",
    "parse_readable_atoms",
    "sat_problem_text",
    "condition_count",
    "length_bucket",
    "SAT_PROGRAM_OPEN",
    "SAT_PROGRAM_CLOSE",
    "COORD_W",
]
