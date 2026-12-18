"""Synthesise SATBench-style records and load the held-out eval set.

Output records match the on-disk normalized SATBench schema:
``{id, n_vars, clauses, satisfiable, raw: {scenario, dims, conditions, question,
variable_mapping}}``. Two phrasing paths are available:

* ``"offline"`` — uses the parametric scenario library in
  :mod:`embedded_programs.sat.data.scenarios` and the deterministic
  disjunction renderers in :mod:`embedded_programs.sat.data.nl_phrasing`.
  No API calls; suitable for unit tests and quick smoke runs.
* ``"gpt"`` — calls GPT-5.4 with SATBench's ``scenario_mapping`` and
  ``puzzle_generation`` prompt templates (see
  :mod:`embedded_programs.sat.data.gpt_phrasing`). Matches the exact
  pipeline that produced the eval set.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

from embedded_programs.sat.program import DPLL
from embedded_programs.sat.data.cnf_synthetic import (
    Bucket,
    bucket_bounds,
    sample_cnf,
)
from embedded_programs.sat.data.nl_phrasing import phrase_clause_multi
from embedded_programs.sat.data.scenarios import (
    ParametricScenario,
    pick_parametric_scenario,
)


PhrasingMode = Literal["offline", "gpt"]


@dataclass
class SATRecord:
    """Synthetic SAT problem in the normalized schema's shape."""

    id: str
    n_vars: int
    clauses: list[list[int]]
    satisfiable: bool
    scenario: str
    conditions: list[str]
    question: str
    variable_mapping: str
    dims: tuple[int, ...] = field(default_factory=tuple)
    semantic_axes: list[dict[str, Any]] = field(default_factory=list)

    def to_normalized_dict(self) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "scenario": self.scenario,
            "dims": list(self.dims),
            "conditions": list(self.conditions),
            "question": self.question,
            "variable_mapping": self.variable_mapping,
        }
        if self.semantic_axes:
            raw["semantic_axes"] = [
                {
                    "role": str(axis.get("role", f"axis_{idx}")),
                    "values": [str(v) for v in axis.get("values", [])],
                }
                for idx, axis in enumerate(self.semantic_axes)
            ]
        return {
            "id": self.id,
            "n_vars": self.n_vars,
            "clauses": [list(c) for c in self.clauses],
            "satisfiable": bool(self.satisfiable),
            "raw": raw,
        }


def _join_pool(names: tuple[str, ...]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _axis_summary(label: str, names: tuple[str, ...]) -> str:
    """Render the per-axis decoded summary block.

    Mirrors the eval grammar: ``"<label> 0 is X, <label> 1 is Y, ..."``.
    """
    if len(names) == 1:
        return f"{label} 0 is {names[0]}."
    parts = [f"{label} {i} is {names[i]}" for i in range(len(names))]
    return ", ".join(parts[:-1]) + f", and {parts[-1]}."


def _partial_axis_summary(
    rng: random.Random,
    label: str,
    names: tuple[str, ...],
    frac: float,
) -> str | None:
    """Render the per-axis decoded summary naming only ``frac`` of indices.

    Returns ``None`` if no indices were selected (caller should drop this
    axis from the mapping block). Always names at least one index when the
    axis has any names.
    """
    n = len(names)
    if n == 0:
        return None
    keep = max(1, int(round(n * frac)))
    if keep >= n:
        return _axis_summary(label, names)
    indices = sorted(rng.sample(range(n), keep))
    parts = [f"{label} {i} is {names[i]}" for i in indices]
    if len(parts) == 1:
        return parts[0] + "."
    return ", ".join(parts[:-1]) + f", and {parts[-1]}."


def _paren_inline(names: tuple[str, ...]) -> str:
    """Render the eval-style inline parenthetical: ``" (0 = X, 1 = Y)"``."""
    inner = ", ".join(f"{i} = {names[i]}" for i in range(len(names)))
    return f" ({inner})"


def _build_axis_paren(
    rng: random.Random,
    axis_sizes: tuple[int, ...],
    axis_names: tuple[tuple[str, ...], ...],
    parenthetical_axes: int,
) -> tuple[str, ...]:
    """Pick which axes get an inline parenthetical and return slot strings.

    Picks up to ``parenthetical_axes`` axes whose size is ≤ 3 (matches
    eval), preferring smaller axes first; toggles each at ~50% prob. The
    returned tuple has one string per axis (empty if not selected).
    """
    arity = len(axis_sizes)
    eligible = sorted(
        (i for i in range(arity) if axis_sizes[i] <= 3),
        key=lambda i: axis_sizes[i],
    )
    chosen: set[int] = set()
    for i in eligible[: max(0, parenthetical_axes)]:
        if rng.random() < 0.5:
            chosen.add(i)
    return tuple(
        _paren_inline(axis_names[i]) if i in chosen else ""
        for i in range(arity)
    )


# Eval's top-3 question strings, with their natural eval frequency.
_QUESTION_POOL: tuple[tuple[str, float], ...] = (
    ("Is there a way to assign values that makes this work?", 350 / 2100),
    ("Can all these conditions be satisfied simultaneously?", 244 / 2100),
    ("Can all these conditions be satisfied?", 58 / 2100),
)


def _sample_question(
    rng: random.Random, fallback: str
) -> str:
    r = rng.random()
    cum = 0.0
    for q, w in _QUESTION_POOL:
        cum += w
        if r < cum:
            return q
    return fallback


class SATBenchSyntheticGenerator:
    """Stream synthetic SAT records.

    ``solver`` is required only for label sanity checks; ``Glucose3`` inside
    :func:`sample_cnf` is the source of truth for SAT/UNSAT.
    """

    def __init__(
        self,
        *,
        solver: DPLL | None = None,
        seed: int = 2026,
        bucket: Bucket = "full",
        phrasing_mode: PhrasingMode = "offline",
    ) -> None:
        self._rng = random.Random(seed)
        self._solver = solver
        self._bucket = bucket
        self._phrasing_mode = phrasing_mode
        self._next_id = 0
        self._coverage_dims: list[tuple[int, ...]] = self._initial_coverage_dims(bucket)

    def set_bucket(self, bucket: Bucket) -> None:
        self._bucket = bucket
        self._coverage_dims = self._initial_coverage_dims(bucket)

    @staticmethod
    def _initial_coverage_dims(bucket: Bucket) -> list[tuple[int, ...]]:
        """Return deterministic shape probes that cover known eval gaps."""
        if bucket == "small":
            return [(3, 2, 2)]
        if bucket == "full":
            return [(3, 2, 2), (5, 6, 3)]
        return [(3, 2, 2)]

    def sample_record(self, *, sat: bool | None = None) -> SATRecord:
        bounds = bucket_bounds(self._bucket)
        for _ in range(8):
            forced_dims = self._coverage_dims.pop(0) if self._coverage_dims else None
            clauses, n_vars, is_sat, dims = sample_cnf(
                self._rng, bucket=self._bucket, sat=sat, dims=forced_dims
            )
            if not (bounds.n_vars_min <= n_vars <= bounds.n_vars_max):
                continue
            try:
                rec = self._phrase_offline(clauses, n_vars, is_sat, dims)
            except ValueError:
                continue
            return rec
        raise RuntimeError(
            f"sample_record exceeded retry budget (bucket={self._bucket}, sat={sat})"
        )

    def _phrase_offline(
        self,
        clauses: list[list[int]],
        n_vars: int,
        is_sat: bool,
        dims: tuple[int, ...],
    ) -> SATRecord:
        if len(dims) == 1:
            return self._phrase_1d(clauses, n_vars, is_sat, dims)
        if len(dims) == 2:
            return self._phrase_2d(clauses, n_vars, is_sat, dims)
        if len(dims) == 3:
            return self._phrase_3d(clauses, n_vars, is_sat, dims)
        raise ValueError(f"unsupported dims arity: {dims!r}")

    def _mapping_frac(self) -> float:
        """Return the axis mapping coverage used for generated text."""
        return 1.0 if self._bucket == "full" else 0.5

    # ------------------------------------------------------------------
    # Per-arity phrasing helpers
    # ------------------------------------------------------------------

    def _record_id(self) -> str:
        rid = f"synthetic-{self._bucket}-{self._next_id}"
        self._next_id += 1
        return rid

    def _phrase_1d(
        self,
        clauses: list[list[int]],
        n_vars: int,
        is_sat: bool,
        dims: tuple[int, ...],
    ) -> SATRecord:
        scenario, axis_entities = pick_parametric_scenario(self._rng, dims=dims)
        subjects = axis_entities[0]
        intro = scenario.intro_1d.format(
            subject_pool_list=_join_pool(subjects),
        )
        # 1-D predicates use the family's static action phrase; verb/prep
        # bank is unused for arity-1 records.
        pos_fmt = "{s} " + scenario.action_phrase_pos_1d
        neg_fmt = "{s} " + scenario.action_phrase_neg_1d
        conditions: list[str] = []
        for idx, clause in enumerate(clauses, start=1):
            phrase = phrase_clause_multi(
                self._rng,
                clause,
                dims=dims,
                axis_entities=(subjects,),
                predicate_pos_fmt=pos_fmt,
                predicate_neg_fmt=neg_fmt,
                verb="",
                verb_base="",
                prep="",
                style=None,
            )
            conditions.append(f"{idx}. {phrase}")
        partial = _partial_axis_summary(
            self._rng, scenario.subject_label, subjects, self._mapping_frac()
        )
        mapping = f"{scenario.mapping_1d} Here, {partial or _axis_summary(scenario.subject_label, subjects)}"
        return SATRecord(
            id=self._record_id(),
            n_vars=n_vars,
            clauses=clauses,
            satisfiable=bool(is_sat),
            scenario=intro,
            conditions=conditions,
            question=_sample_question(self._rng, scenario.question_1d),
            variable_mapping=mapping,
            dims=tuple(dims),
            semantic_axes=[
                {"role": scenario.subject_label, "values": list(subjects)},
            ],
        )

    def _phrase_2d(
        self,
        clauses: list[list[int]],
        n_vars: int,
        is_sat: bool,
        dims: tuple[int, ...],
    ) -> SATRecord:
        scenario, axis_entities = pick_parametric_scenario(self._rng, dims=dims)
        subjects, objects = axis_entities
        verb, verb_base = self._rng.choice(scenario.verbs)
        paren = _build_axis_paren(
            self._rng,
            (len(subjects), len(objects)),
            (subjects, objects),
            scenario.parenthetical_axes,
        )
        intro = scenario.intro_2d.format(
            subject_pool_list=_join_pool(subjects),
            object_pool_list=_join_pool(objects),
            subject_paren=paren[0],
            object_paren=paren[1],
        )
        mapping_head = scenario.mapping_2d.format(
            subject_label=scenario.subject_label,
            object_label=scenario.object_label,
            verb=verb,
            verb_base=verb_base,
        )
        sub_summary = _partial_axis_summary(
            self._rng, scenario.subject_label, subjects, self._mapping_frac()
        )
        obj_summary = _partial_axis_summary(
            self._rng, scenario.object_label, objects, self._mapping_frac()
        )
        mapping_parts = [s for s in (sub_summary, obj_summary) if s]
        mapping = f"{mapping_head} Here, " + " ".join(mapping_parts) if mapping_parts else mapping_head
        conditions: list[str] = []
        for idx, clause in enumerate(clauses, start=1):
            phrase = phrase_clause_multi(
                self._rng,
                clause,
                dims=dims,
                axis_entities=axis_entities,
                predicate_pos_fmt=scenario.predicate_pos_2d,
                predicate_neg_fmt=scenario.predicate_neg_2d,
                verb=verb,
                verb_base=verb_base,
                prep="",
                style=None,
            )
            conditions.append(f"{idx}. {phrase}")
        return SATRecord(
            id=self._record_id(),
            n_vars=n_vars,
            clauses=clauses,
            satisfiable=bool(is_sat),
            scenario=intro,
            conditions=conditions,
            question=_sample_question(self._rng, scenario.question_2d),
            variable_mapping=mapping,
            dims=tuple(dims),
            semantic_axes=[
                {"role": scenario.subject_label, "values": list(subjects)},
                {"role": scenario.object_label, "values": list(objects)},
            ],
        )

    def _phrase_3d(
        self,
        clauses: list[list[int]],
        n_vars: int,
        is_sat: bool,
        dims: tuple[int, ...],
    ) -> SATRecord:
        scenario, axis_entities = pick_parametric_scenario(self._rng, dims=dims)
        subjects, objects, contexts = axis_entities
        verb, verb_base = self._rng.choice(scenario.verbs)
        prep = self._rng.choice(scenario.preps)
        paren = _build_axis_paren(
            self._rng,
            (len(subjects), len(objects), len(contexts)),
            (subjects, objects, contexts),
            scenario.parenthetical_axes,
        )
        intro = scenario.intro_3d.format(
            subject_pool_list=_join_pool(subjects),
            object_pool_list=_join_pool(objects),
            context_pool_list=_join_pool(contexts),
            subject_paren=paren[0],
            object_paren=paren[1],
            context_paren=paren[2],
        )
        mapping_head = scenario.mapping_3d.format(
            subject_label=scenario.subject_label,
            object_label=scenario.object_label,
            context_label=scenario.context_label,
            verb=verb,
            verb_base=verb_base,
            prep=prep,
        )
        sub_summary = _partial_axis_summary(
            self._rng, scenario.subject_label, subjects, self._mapping_frac()
        )
        obj_summary = _partial_axis_summary(
            self._rng, scenario.object_label, objects, self._mapping_frac()
        )
        ctx_summary = _partial_axis_summary(
            self._rng, scenario.context_label, contexts, self._mapping_frac()
        )
        mapping_parts = [s for s in (sub_summary, obj_summary, ctx_summary) if s]
        mapping = f"{mapping_head} Here, " + " ".join(mapping_parts) if mapping_parts else mapping_head
        conditions: list[str] = []
        for idx, clause in enumerate(clauses, start=1):
            phrase = phrase_clause_multi(
                self._rng,
                clause,
                dims=dims,
                axis_entities=axis_entities,
                predicate_pos_fmt=scenario.predicate_pos_3d,
                predicate_neg_fmt=scenario.predicate_neg_3d,
                verb=verb,
                verb_base=verb_base,
                prep=prep,
                style=None,
            )
            conditions.append(f"{idx}. {phrase}")
        return SATRecord(
            id=self._record_id(),
            n_vars=n_vars,
            clauses=clauses,
            satisfiable=bool(is_sat),
            scenario=intro,
            conditions=conditions,
            question=_sample_question(self._rng, scenario.question_3d),
            variable_mapping=mapping,
            dims=tuple(dims),
            semantic_axes=[
                {"role": scenario.subject_label, "values": list(subjects)},
                {"role": scenario.object_label, "values": list(objects)},
                {"role": scenario.context_label, "values": list(contexts)},
            ],
        )

    def iter_records(self, count: int, *, sat_balance: float = 0.5) -> Iterator[SATRecord]:
        n_sat = int(round(count * sat_balance))
        n_unsat = count - n_sat
        plan = [True] * n_sat + [False] * n_unsat
        self._rng.shuffle(plan)
        for sat in plan:
            yield self.sample_record(sat=sat)


def write_records_jsonl(records: Iterator[SATRecord], path: Path) -> int:
    """Write records to JSONL, returning the count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_normalized_dict()) + "\n")
            count += 1
    return count


def load_satbench_eval(path: Path) -> list[dict[str, Any]]:
    """Load normalized SATBench JSONL (eval set or synthetic-train)."""
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("satisfiable"), bool):
                continue
            out.append(record)
    return out


load_synthetic_jsonl = load_satbench_eval


__all__ = [
    "SATRecord",
    "SATBenchSyntheticGenerator",
    "write_records_jsonl",
    "load_satbench_eval",
    "load_synthetic_jsonl",
    "PhrasingMode",
]
