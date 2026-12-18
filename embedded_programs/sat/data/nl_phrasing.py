"""Natural-language phrasings of CNF clauses.

Given a clause (signed-int list) and a variable→entity mapping (1-D) or
per-axis entity pools + ``dims`` (multi-D), the ``phrase_clause`` /
``phrase_clause_multi`` helpers return one of several disjunction phrasings.
Variants:

* ``"either"`` — "Either X, or Y."
* ``"alt"`` — "X, or alternatively Y."
* ``"at_least"`` — "At least one of: X; Y."
* ``"any_of"`` — "Any of the following must hold: X; Y."
"""
from __future__ import annotations

import random
from typing import Sequence

from embedded_programs.sat.data._satbench.cnf_utils import decode
from embedded_programs.sat.data.scenarios import Scenario


def _atom(scenario: Scenario, lit: int, entity: str) -> str:
    if lit > 0:
        return scenario.predicate_pos(entity)
    return scenario.predicate_neg(entity)


def _join_or(parts: Sequence[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]}, or {parts[1]}"
    return ", ".join(parts[:-1]) + f", or {parts[-1]}"


def _phrase_either(parts: Sequence[str]) -> str:
    if len(parts) == 1:
        return parts[0].capitalize() + "."
    return "Either " + _join_or(parts) + "."


def _phrase_alt(parts: Sequence[str]) -> str:
    if len(parts) == 1:
        return parts[0].capitalize() + "."
    if len(parts) == 2:
        return f"{parts[0].capitalize()}, or alternatively {parts[1]}."
    head, *rest = parts
    return f"{head.capitalize()}, or alternatively {_join_or(rest)}."


def _phrase_at_least(parts: Sequence[str]) -> str:
    return "At least one of the following must hold: " + "; ".join(parts) + "."


def _phrase_any_of(parts: Sequence[str]) -> str:
    return "Any of these must be true: " + "; ".join(parts) + "."


# Eval is 87.8% "Either … or …"; we bias style sampling to match.
PHRASINGS = ("either", "alt", "at_least")
_PHRASING_WEIGHTS = (0.90, 0.05, 0.05)


def _sample_style(rng: random.Random) -> str:
    r = rng.random()
    cum = 0.0
    for style, w in zip(PHRASINGS, _PHRASING_WEIGHTS):
        cum += w
        if r < cum:
            return style
    return PHRASINGS[0]


def phrase_clause(
    rng: random.Random,
    clause: Sequence[int],
    *,
    scenario: Scenario,
    var_to_entity: dict[int, str],
    style: str | None = None,
) -> str:
    """Render one CNF clause as a natural-language disjunction."""
    parts = [_atom(scenario, lit, var_to_entity[abs(lit)]) for lit in clause]
    chosen = style or _sample_style(rng)
    if chosen == "either":
        return _phrase_either(parts)
    if chosen == "alt":
        return _phrase_alt(parts)
    if chosen == "at_least":
        return _phrase_at_least(parts)
    if chosen == "any_of":
        return _phrase_any_of(parts)
    raise ValueError(f"unknown phrasing: {chosen}")


def phrase_clause_multi(
    rng: random.Random,
    clause: Sequence[int],
    *,
    dims: tuple[int, ...],
    axis_entities: tuple[Sequence[str], ...],
    predicate_pos_fmt: str,
    predicate_neg_fmt: str,
    verb: str,
    verb_base: str,
    prep: str,
    style: str | None = None,
) -> str:
    """Render one CNF clause as a NL disjunction for multi-dim scenarios.

    Each literal's ``var_id`` is decoded row-major into a per-axis index via
    :func:`embedded_programs.sat.data._satbench.cnf_utils.decode`. The
    ``predicate_*_fmt`` strings receive ``{s}``, ``{o}``, ``{c}``, ``{verb}``,
    and ``{prep}`` slots; missing axes are passed empty strings so a 2-D
    template can ignore ``{c}`` / ``{prep}``.
    """
    arity = len(dims)
    if arity not in (1, 2, 3):
        raise ValueError(f"phrase_clause_multi expects 1/2/3-D dims, got {dims!r}")
    if len(axis_entities) != arity:
        raise ValueError(
            f"axis_entities arity {len(axis_entities)} != dims arity {arity}"
        )
    parts: list[str] = []
    for lit in clause:
        idx = decode(abs(int(lit)), list(dims))
        s = axis_entities[0][idx[0]]
        o = axis_entities[1][idx[1]] if arity >= 2 else ""
        c = axis_entities[2][idx[2]] if arity == 3 else ""
        fmt = predicate_pos_fmt if lit > 0 else predicate_neg_fmt
        parts.append(
            fmt.format(s=s, o=o, c=c, verb=verb, verb_base=verb_base, prep=prep)
        )
    chosen = style or _sample_style(rng)
    if chosen == "either":
        return _phrase_either(parts)
    if chosen == "alt":
        return _phrase_alt(parts)
    if chosen == "at_least":
        return _phrase_at_least(parts)
    if chosen == "any_of":
        return _phrase_any_of(parts)
    raise ValueError(f"unknown phrasing: {chosen}")


__all__ = ["PHRASINGS", "phrase_clause", "phrase_clause_multi"]
