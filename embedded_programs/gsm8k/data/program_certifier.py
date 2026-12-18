"""Staged, atomic certification of executor programs across wording siblings."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import torch

from embedded_programs.gsm8k.program.arith_kernels import canonicalize
from embedded_programs.compilers._ops import OP_NOP
from embedded_programs.gsm8k.data.fiber_search import (
    group_extensional,
    probe_value_sets,
    program_signature,
)
from embedded_programs.gsm8k.data.group_fiber_search import (
    GroupSearchLimits,
    search_group_fiber,
)

Program = list[list[int]]


@dataclass(frozen=True)
class CohortRow:
    """One readable answer-only row in exact executor input form."""

    record: dict
    mantissas: tuple[int, ...]
    exponents: tuple[int, ...]
    target_mantissa: int
    target_exponent: int
    num_text: int
    fiber_key: str

    @property
    def width(self) -> int:
        return len(self.mantissas)


@dataclass(frozen=True)
class CertificationLimits:
    min_siblings: int = 3
    global_proposal_cap: int = 4096
    cohort_deadline_s: float = 90.0
    max_search_siblings: int = 8
    max_programs: int = 48
    search_tiers: tuple[GroupSearchLimits, ...] = ()


@dataclass
class CertificationResult:
    rows: list[dict]
    audits: list[dict]


def _frozen(program: Program) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(map(int, row)) for row in program)


class ProposalBank:
    """Deduplicated member and width-global proposals from the raw answer cache."""

    def __init__(self, by_key, global_by_width) -> None:
        self.by_key = by_key
        self.global_by_width = global_by_width

    @classmethod
    def from_entries(cls, entries: Iterable[dict], *,
                     global_cap: int | None = None) -> "ProposalBank":
        by_key_frozen: dict[str, dict[tuple, Program]] = {}
        width_by_key: dict[str, int] = {}
        for entry in entries:
            key, width = str(entry["key"]), int(entry["num_operands"])
            width_by_key[key] = width
            for program in entry.get("programs", []):
                candidate = [list(map(int, op)) for op in program]
                signature = program_signature(candidate, width)
                by_key_frozen.setdefault(key, {}).setdefault(signature, candidate)
        support: dict[int, Counter] = {}
        representatives: dict[int, dict[tuple, Program]] = {}
        for key, row_unique in by_key_frozen.items():
            width = width_by_key[key]
            counts, reps = support.setdefault(width, Counter()), representatives.setdefault(width, {})
            for signature, candidate in row_unique.items():
                counts[signature] += 1
                reps.setdefault(signature, candidate)
        by_key = {key: list(programs.values()) for key, programs in by_key_frozen.items()}
        global_by_width = {}
        for width, counts in support.items():
            reps = representatives[width]
            ranked = [
                reps[signature]
                for signature in sorted(
                    counts,
                    key=lambda sig: (-counts[sig], len(reps[sig]), sig),
                )
            ]
            global_by_width[width] = ranked[:global_cap] if global_cap is not None else ranked
        return cls(by_key, global_by_width)

    @classmethod
    def load(cls, path: str | Path | None, *, global_cap: int | None = None) -> "ProposalBank":
        if not path:
            return cls({}, {})
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_entries(
                (json.loads(line) for line in handle if line.strip()),
                global_cap=global_cap,
            )

    def proposals(self, rows: list[CohortRow], global_cap: int) -> list[Program]:
        """Member union first, followed by ranked global proposals for this width."""
        width = rows[0].width
        unique: dict[tuple, Program] = {}
        for row in sorted(rows, key=lambda item: item.fiber_key):
            for program in self.by_key.get(row.fiber_key, ()):
                unique.setdefault(program_signature(program, width), program)
        for program in self.global_by_width.get(width, ())[:max(0, global_cap)]:
            unique.setdefault(program_signature(program, width), program)
        return list(unique.values())


def _verdict_matrix(solver, rows: list[CohortRow], programs: list[Program]) -> list[list[bool]]:
    """Execute the complete row/program Cartesian product in one solver call."""
    if not programs:
        return [[] for _ in rows]
    n_rows, n_programs, width = len(rows), len(programs), rows[0].width
    expression = torch.full(
        (n_programs, solver.max_ops, 4), -1, dtype=torch.long)
    expression[:, :, 0] = OP_NOP
    for index, program in enumerate(programs):
        expression[index, :len(program)] = torch.tensor(program, dtype=torch.long)
    ms = torch.tensor([row.mantissas for row in rows], dtype=torch.long) \
        .repeat_interleave(n_programs, dim=0)
    es = torch.tensor([row.exponents for row in rows], dtype=torch.long) \
        .repeat_interleave(n_programs, dim=0)
    expression = expression.repeat(n_rows, 1, 1)
    count = torch.full((n_rows * n_programs,), width, dtype=torch.long)
    out_m, out_e, status = solver.solve_program(ms, es, expression, count)
    out_m, out_e = canonicalize(out_m, out_e)
    target_m = torch.tensor([row.target_mantissa for row in rows], dtype=torch.long) \
        .repeat_interleave(n_programs)
    target_e = torch.tensor([row.target_exponent for row in rows], dtype=torch.long) \
        .repeat_interleave(n_programs)
    target_m, target_e = canonicalize(target_m, target_e)
    valid = ((status == 0) & (out_m == target_m) & (out_e == target_e))
    return valid.reshape(n_rows, n_programs).tolist()


def _whole_cohort_survivors(solver, rows, programs):
    if not programs:
        return [], []
    matrix = _verdict_matrix(solver, rows, programs)
    keep = [all(matrix[r][i] for r in range(len(rows))) for i in range(len(programs))]
    return [program for program, ok in zip(programs, keep) if ok], matrix


def _initial_search_rows(rows, bank, proposals, proposal_matrix, count=3):
    """Pick the narrowest raw fiber, then maximally discriminating counterexamples."""
    nonempty = [row for row in rows if bank.by_key.get(row.fiber_key)]
    first = min(nonempty, key=lambda row: (len(bank.by_key[row.fiber_key]), row.fiber_key)) \
        if nonempty else min(rows, key=lambda row: row.fiber_key)
    selected = [first]
    surviving = list(range(len(proposals)))
    while len(selected) < min(count, len(rows)):
        remaining = [row for row in rows if row not in selected]
        scored = []
        for row in remaining:
            verdict = proposal_matrix[rows.index(row)] if proposals else []
            eliminated = sum(not verdict[i] for i in surviving)
            scored.append((eliminated, row.fiber_key, row, verdict))
        _, _, chosen, verdict = min(scored, key=lambda item: (-item[0], item[1]))
        selected.append(chosen)
        surviving = [i for i in surviving if verdict[i]]
    return selected


def _balance_functions(solver, programs, row: CohortRow, cap: int):
    programs = sorted(programs, key=lambda p: (len(p), _frozen(p)))
    probes = probe_value_sets(row.mantissas, row.exponents, row.width, row.fiber_key)
    class_of, n_classes = group_extensional(solver, programs, row.width, probes)
    members: dict[int, list[Program]] = {}
    for program, class_id in zip(programs, class_of):
        members.setdefault(class_id, []).append(program)
    kept, round_index = [], 0
    while len(kept) < cap:
        batch = [members[class_id][round_index] for class_id in sorted(members)
                 if round_index < len(members[class_id])]
        if not batch:
            break
        kept.extend(batch[:cap - len(kept)])
        round_index += 1
    return kept, n_classes


def _emit_rows(rows, programs, n_classes):
    emitted = []
    for row in rows:
        record = row.record
        emitted.append({
            "question": record["question"],
            "answer_value": record["answer_value"],
            "options": record.get("options"),
            "group": record.get("_group") or record.get("group"),
            "num_text": row.num_text,
            "num_operands": row.width,
            "n_siblings": len(rows),
            "n_classes": n_classes,
            "fiber_key": row.fiber_key,
            "programs": programs,
        })
    return emitted


def _certify_cohort(rows, solver, bank, limits, group_key):
    started = time.monotonic()
    proposals = [program for program in bank.proposals(rows, limits.global_proposal_cap)
                 if len(program) <= solver.max_ops]
    survivors, proposal_matrix = _whole_cohort_survivors(solver, rows, proposals)
    audit = {
        "group": group_key,
        "width": rows[0].width,
        "members": len(rows),
        "proposal_unique": len(proposals),
        "proposal_certified": len(survivors),
        "stage": "proposal" if survivors else "search",
        "tiers": [],
    }
    if survivors:
        kept, n_classes = _balance_functions(solver, survivors, rows[0], limits.max_programs)
        audit |= {"programs": len(kept), "function_classes": n_classes,
                  "elapsed_s": time.monotonic() - started, "failure_reason": None}
        return _emit_rows(rows, kept, n_classes), audit

    selected = _initial_search_rows(rows, bank, proposals, proposal_matrix)
    for tier_index, tier in enumerate(limits.search_tiers):
        while len(selected) <= min(limits.max_search_siblings, len(rows)):
            remaining_s = limits.cohort_deadline_s - (time.monotonic() - started)
            if remaining_s <= 0:
                audit["failure_reason"] = "cohort_deadline"
                break
            effective = replace(tier, deadline_s=min(tier.deadline_s, remaining_s))
            searched = search_group_fiber(
                [row.mantissas for row in selected],
                [row.exponents for row in selected],
                [row.target_mantissa for row in selected],
                [row.target_exponent for row in selected],
                effective,
            )
            full, matrix = _whole_cohort_survivors(solver, rows, searched.programs)
            audit["tiers"].append({
                "tier": tier_index,
                "depth": tier.max_depth,
                "reuse": tier.allow_reuse,
                "search_siblings": len(selected),
                **searched.stats,
                "full_cohort_hits": len(full),
            })
            if full:
                kept, n_classes = _balance_functions(
                    solver, full, rows[0], limits.max_programs)
                audit |= {"stage": f"search_tier_{tier_index}", "programs": len(kept),
                          "function_classes": n_classes,
                          "elapsed_s": time.monotonic() - started,
                          "failure_reason": None}
                return _emit_rows(rows, kept, n_classes), audit
            if not searched.programs or len(selected) >= min(
                    limits.max_search_siblings, len(rows)):
                break
            selected_keys = {row.fiber_key for row in selected}
            candidates = []
            for row_index, row in enumerate(rows):
                if row.fiber_key in selected_keys:
                    continue
                rejected = sum(not verdict for verdict in matrix[row_index])
                candidates.append((rejected, row.fiber_key, row))
            if not candidates:
                break
            selected.append(min(candidates, key=lambda item: (-item[0], item[1]))[2])
        if audit.get("failure_reason") == "cohort_deadline":
            break

    audit.setdefault("failure_reason", "no_certified_program")
    audit |= {"programs": 0, "function_classes": 0,
              "elapsed_s": time.monotonic() - started}
    return [], audit


def certify_group(
    rows: list[CohortRow],
    solver,
    proposal_bank: ProposalBank,
    limits: CertificationLimits,
) -> CertificationResult:
    """Certify each operand-width cohort independently and emit each atomically."""
    by_width: dict[int, list[CohortRow]] = {}
    for row in rows:
        by_width.setdefault(row.width, []).append(row)
    emitted, audits = [], []
    group_key = str(rows[0].record.get("_group") or rows[0].record.get("group")) if rows else ""
    for width in sorted(by_width):
        cohort = sorted(by_width[width], key=lambda row: row.fiber_key)
        if len(cohort) < limits.min_siblings:
            audits.append({"group": group_key, "width": width, "members": len(cohort),
                           "stage": "ineligible", "failure_reason": "too_few_siblings",
                           "programs": 0, "tiers": []})
            continue
        cohort_rows, audit = _certify_cohort(
            cohort, solver, proposal_bank, limits, group_key)
        # Atomicity: _certify_cohort either verifies one shared set or emits nothing.
        emitted.extend(cohort_rows)
        audits.append(audit)
    return CertificationResult(emitted, audits)


def write_fiber_cache(path: str | Path, rows: Iterable[dict], *,
                      heldout_keys: set[str] | None = None) -> int:
    """Write one certified entry per content key, excluding held-out keys."""
    heldout = heldout_keys or set()
    unique = {}
    for row in rows:
        key = str(row["fiber_key"])
        if key not in heldout:
            unique.setdefault(key, row)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for key in sorted(unique):
            row = unique[key]
            handle.write(json.dumps({
                "key": key,
                "n_ops": 0,
                "num_operands": row["num_operands"],
                "programs": row["programs"],
                "class_of": [0] * len(row["programs"]),
                "n_classes": row["n_classes"],
                "singleton": row["n_classes"] == 1,
                "n_raw": len(row["programs"]),
                "budget_hit": False,
            }, sort_keys=True) + "\n")
    return len(unique)


DEFAULT_SEARCH_TIERS = (
    GroupSearchLimits(8, 500_000, 512, 48, False, 4096, 90),
    GroupSearchLimits(8, 2_000_000, 2_048, 48, False, 4096, 90),
    GroupSearchLimits(6, 500_000, 512, 48, True, 4096, 90),
    GroupSearchLimits(8, 2_000_000, 2_048, 48, True, 4096, 90),
)


__all__ = [
    "CertificationLimits",
    "CertificationResult",
    "CohortRow",
    "DEFAULT_SEARCH_TIERS",
    "ProposalBank",
    "certify_group",
    "write_fiber_cache",
]
