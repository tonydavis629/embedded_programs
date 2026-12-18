"""SATBench source profiles and structural detectors.

The production generator samples from real SATBench rows instead of a small
hand-written shape table.  A slot is one source row's structural target:
label, raw dimensions, clause count, width profile, active-variable fill, and
the conflict strategy inferred from SATBench's reason text.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


SATBENCH_STRATEGIES = ("cycle", "frozen", "exactly_one_blocked", "full_block", "xor_chain")


@dataclass(frozen=True)
class SATBenchSlot:
    """Structural target extracted from one real SATBench row."""

    template: dict[str, Any]
    template_id: str
    scenario: str
    variable_mapping: str
    question: str
    source_conditions: tuple[str, ...]
    satisfiable: bool
    dims: tuple[int, ...]
    source_n_vars: int
    num_clauses: int
    max_clause_len: int
    width_counts: tuple[tuple[int, int], ...]
    active_raw_vars: tuple[int, ...]
    active_vars: int
    active_fill: float
    clauses_per_active_var: float
    token_count: int
    token_bucket: str
    strategy: str
    source_flags: dict[str, bool]
    connector_flags: dict[str, bool]
    scenario_head: str
    question_string: str

    def sample_width(self, rng: Any) -> int:
        """Sample a clause width from the source row's width histogram."""
        total = sum(count for _, count in self.width_counts)
        if total <= 0:
            return max(1, min(3, self.max_clause_len))
        draw = rng.randrange(total)
        seen = 0
        for width, count in self.width_counts:
            seen += count
            if draw < seen:
                return max(1, int(width))
        return max(1, int(self.width_counts[-1][0]))


def source_clauses(row: dict[str, Any]) -> list[list[int]]:
    """Return raw SATBench clauses, preferring preserved ``raw.source_*``."""
    raw = row.get("raw") or {}
    clauses = raw.get("source_clauses") or raw.get("clauses") or row.get("clauses") or []
    return [[int(lit) for lit in clause if int(lit) != 0] for clause in clauses]


def source_dims(row: dict[str, Any]) -> tuple[int, ...]:
    """Return the raw SATBench variable dimensions."""
    raw = row.get("raw") or {}
    dims = raw.get("source_dims") or raw.get("dims") or [row.get("n_vars", 1)]
    return tuple(max(1, int(d)) for d in dims)


def source_n_vars(row: dict[str, Any]) -> int:
    """Return the raw namespace size; by definition this is ``product(dims)``."""
    dims = source_dims(row)
    return int(math.prod(dims))


def text_for_record(row: dict[str, Any]) -> str:
    """Concatenate the SATBench prose fields used for token buckets."""
    raw = row.get("raw") or {}
    return "\n".join(
        part
        for part in [
            str(raw.get("scenario", "")),
            str(raw.get("variable_mapping", "")),
            " ".join(str(c) for c in raw.get("conditions") or []),
            str(raw.get("question", "")),
        ]
        if part.strip()
    )


def source_scenario(row: dict[str, Any]) -> str:
    """Return the source SATBench scenario prose exactly as stored."""
    return str((row.get("raw") or {}).get("scenario", "")).strip()


def source_variable_mapping(row: dict[str, Any]) -> str:
    """Return the source SATBench variable mapping exactly as stored."""
    return str((row.get("raw") or {}).get("variable_mapping", "")).strip()


def source_question(row: dict[str, Any]) -> str:
    """Return the source SATBench final question exactly as stored."""
    return str((row.get("raw") or {}).get("question", "")).strip()


def source_conditions(row: dict[str, Any]) -> tuple[str, ...]:
    """Return source SATBench conditions, preserving their stored wording."""
    raw_conditions = (row.get("raw") or {}).get("conditions") or []
    return tuple(str(condition).strip() for condition in raw_conditions if str(condition).strip())


def word_count(text: str) -> int:
    return len(re.findall(r"\b\S+\b", text))


def active_vars(clauses: list[list[int]]) -> int:
    """Return the number of distinct variables used by ``clauses``."""
    return len({abs(int(lit)) for clause in clauses for lit in clause if int(lit) != 0})


def active_raw_vars(clauses: list[list[int]]) -> tuple[int, ...]:
    """Return sorted raw variable IDs that appear in the source clauses."""
    return tuple(sorted({abs(int(lit)) for clause in clauses for lit in clause if int(lit) != 0}))


def scenario_head(text: str, *, words: int = 8) -> str:
    """Return a stable short scenario prefix for collapse audits."""
    return " ".join(str(text).strip().split()[: max(1, int(words))])


def connector_flags(fields: list[str] | tuple[str, ...]) -> dict[str, bool]:
    """Detect surface connectors that can become generated/real tells."""
    text = "\n".join(str(field) for field in fields)
    lower = text.lower()
    return {
        "or_alternatively": "or alternatively" in lower,
        "at_least_one_following": (
            "at least one of the following must hold" in lower
            or "at least one of:" in lower
        ),
        "at_least_one": "at least one" in lower,
        "if_then": bool(re.search(r"\bif\b.+\bthen\b", text, re.IGNORECASE | re.DOTALL)),
        "or_both": "or both" in lower,
        "xml_marker": bool(
            re.search(r"</?\s*(scenario|variable|conditions|final question|question|readable)[^>]*>", text, re.I)
        ),
    }


def infer_strategy(row: dict[str, Any]) -> str:
    """Infer the SATBench structured-core strategy from source metadata."""
    raw = row.get("raw") or {}
    explicit = raw.get("satbench_strategy")
    if explicit in SATBENCH_STRATEGIES:
        return str(explicit)
    reason = str(raw.get("sat_reason") or raw.get("unsat_reason") or "").lower()
    if "cycle conflict" in reason:
        return "cycle"
    if "frozen conflict" in reason:
        return "frozen"
    if "exactly-one conflict" in reason or "exactly-one" in reason:
        return "exactly_one_blocked"
    if "full block" in reason:
        return "full_block"
    if "xor chain" in reason:
        return "xor_chain"
    return "full_block"


def token_bucket(token_count: int) -> str:
    """Coarse source-text length bucket used for short prompt budgets."""
    if token_count < 120:
        return "short"
    if token_count > 260:
        return "long"
    return "medium"


def build_satbench_slots(records: list[dict[str, Any]]) -> list[SATBenchSlot]:
    """Extract one generation slot per source row."""
    slots: list[SATBenchSlot] = []
    for row in records:
        clauses = source_clauses(row)
        dims = source_dims(row)
        n_vars = int(math.prod(dims))
        raw_active = active_raw_vars(clauses)
        active = len(raw_active)
        widths = Counter(len(clause) for clause in clauses)
        tokens = word_count(text_for_record(row))
        scenario = source_scenario(row)
        mapping = source_variable_mapping(row)
        question = source_question(row)
        conditions = source_conditions(row)
        slots.append(
            SATBenchSlot(
                template=row,
                template_id=str(row.get("id", "")),
                scenario=scenario,
                variable_mapping=mapping,
                question=question,
                source_conditions=conditions,
                satisfiable=bool(row.get("satisfiable", False)),
                dims=dims,
                source_n_vars=n_vars,
                num_clauses=max(1, len(clauses)),
                max_clause_len=max((len(clause) for clause in clauses), default=3),
                width_counts=tuple(sorted((int(k), int(v)) for k, v in widths.items())),
                active_raw_vars=raw_active,
                active_vars=active,
                active_fill=active / max(n_vars, 1),
                clauses_per_active_var=len(clauses) / max(active, 1),
                token_count=tokens,
                token_bucket=token_bucket(tokens),
                strategy=infer_strategy(row),
                source_flags=structural_flags(clauses),
                connector_flags=connector_flags((scenario, mapping, question, *conditions)),
                scenario_head=scenario_head(scenario),
                question_string=question,
            )
        )
    return slots


def _literal_pattern(clause: list[int], vars_: tuple[int, ...]) -> tuple[bool, ...]:
    signs = {abs(int(lit)): int(lit) < 0 for lit in clause}
    return tuple(bool(signs[var]) for var in vars_)


def has_truth_table_block(clauses: list[list[int]], *, max_vars: int = 8) -> bool:
    """Detect a visible full block over all assignments to a small var set."""
    patterns: dict[tuple[int, ...], set[tuple[bool, ...]]] = {}
    for clause in clauses:
        vars_ = tuple(sorted(abs(int(lit)) for lit in clause if int(lit) != 0))
        if not vars_ or len(vars_) != len(set(vars_)) or len(vars_) > max_vars:
            continue
        patterns.setdefault(vars_, set()).add(_literal_pattern(clause, vars_))
    return any(len(bits) == 2 ** len(vars_) for vars_, bits in patterns.items())


def has_implication_chain(clauses: list[list[int]], *, min_edges: int = 2) -> bool:
    """Detect chains of binary implications with explicit endpoint pressure."""
    edges: dict[int, set[int]] = {}
    positive_units: set[int] = set()
    negative_units: set[int] = set()
    for clause in clauses:
        if len(clause) == 1:
            lit = int(clause[0])
            (positive_units if lit > 0 else negative_units).add(abs(lit))
        if len(clause) != 2:
            continue
        a, b = int(clause[0]), int(clause[1])
        if a < 0 and b > 0:
            edges.setdefault(abs(a), set()).add(b)
        if b < 0 and a > 0:
            edges.setdefault(abs(b), set()).add(a)

    def walk(start: int, node: int, depth: int, seen: set[int]) -> bool:
        if depth >= min_edges and (node in negative_units or depth >= min_edges + 1):
            return start in positive_units or depth >= min_edges + 1
        for nxt in edges.get(node, set()):
            if nxt in seen:
                continue
            if walk(start, nxt, depth + 1, seen | {nxt}):
                return True
        return False

    return any(walk(start, start, 0, {start}) for start in edges)


def has_amo_unit_contradiction(clauses: list[list[int]], *, max_width: int = 12) -> bool:
    """Detect an at-most-one block plus negative units forbidding all options."""
    negative_pairs = {
        frozenset(abs(int(lit)) for lit in clause)
        for clause in clauses
        if len(clause) == 2 and all(int(lit) < 0 for lit in clause)
    }
    negative_units = {abs(int(clause[0])) for clause in clauses if len(clause) == 1 and int(clause[0]) < 0}
    for clause in clauses:
        vars_ = [int(lit) for lit in clause]
        if not (2 <= len(vars_) <= max_width and all(lit > 0 for lit in vars_)):
            continue
        var_set = {abs(lit) for lit in vars_}
        if not var_set <= negative_units:
            continue
        pairs_ok = all(
            frozenset((left, right)) in negative_pairs
            for i, left in enumerate(sorted(var_set))
            for right in sorted(var_set)[i + 1 :]
        )
        if pairs_ok:
            return True
    return False


def structural_flags(clauses: list[list[int]]) -> dict[str, bool]:
    """Return detectors for the visible structures capped during generation."""
    return {
        "truth_table_block": has_truth_table_block(clauses),
        "implication_chain": has_implication_chain(clauses),
        "amo_unit_contradiction": has_amo_unit_contradiction(clauses),
    }


def width_profile(clauses: list[list[int]]) -> dict[int, int]:
    return dict(Counter(len(clause) for clause in clauses))


def structural_metrics(clauses: list[list[int]], *, source_n_vars: int) -> dict[str, Any]:
    """Return numeric profile fields used by generator gates and reports."""
    active = active_vars(clauses)
    return {
        "num_clauses": len(clauses),
        "active_vars": active,
        "active_fill": active / max(int(source_n_vars), 1),
        "clauses_per_active_var": len(clauses) / max(active, 1),
        "max_clause_len": max((len(clause) for clause in clauses), default=0),
        "width_profile": width_profile(clauses),
        "structural_flags": structural_flags(clauses),
    }


def structural_rate_profile(records: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize detector rates over a row collection."""
    if not records:
        return {
            "truth_table_block": 0.0,
            "implication_chain": 0.0,
            "amo_unit_contradiction": 0.0,
        }
    counts = Counter()
    for row in records:
        for name, present in structural_flags(source_clauses(row)).items():
            counts[name] += int(bool(present))
    return {name: counts[name] / len(records) for name in structural_flags([])}


__all__ = [
    "SATBENCH_STRATEGIES",
    "SATBenchSlot",
    "active_raw_vars",
    "active_vars",
    "build_satbench_slots",
    "connector_flags",
    "has_amo_unit_contradiction",
    "has_implication_chain",
    "has_truth_table_block",
    "infer_strategy",
    "scenario_head",
    "source_clauses",
    "source_conditions",
    "source_dims",
    "source_n_vars",
    "source_question",
    "source_scenario",
    "source_variable_mapping",
    "structural_flags",
    "structural_metrics",
    "structural_rate_profile",
    "text_for_record",
    "word_count",
]
