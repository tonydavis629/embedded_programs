from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningProblem:
    entities: tuple[str, ...]
    predicates: tuple[str, ...]
    variables: dict[tuple[str, tuple[str, ...]], int]
    clauses: tuple[tuple[tuple[int, bool], ...], ...]
    initial_true: frozenset[int]
    initial_false: frozenset[int]
    query_var: int
    query_var_opposite: int
    query_negated: bool
    label: str
