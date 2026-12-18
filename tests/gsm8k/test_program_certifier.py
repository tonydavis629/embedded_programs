"""Behavioral contracts for staged, atomic sibling certification."""
from __future__ import annotations

import json

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.compilers._ops import OP_ADD, OP_MUL
from embedded_programs.gsm8k.data.group_fiber_search import GroupSearchLimits
from embedded_programs.gsm8k.data.program_certifier import (
    CertificationLimits,
    CohortRow,
    ProposalBank,
    certify_group,
    write_fiber_cache,
)


def _row(key, width, values, answer, group="g"):
    return CohortRow(
        record={"question": key, "answer_value": answer, "_group": group},
        mantissas=tuple(values), exponents=(0,) * width,
        target_mantissa=answer, target_exponent=0, num_text=width,
        fiber_key=key,
    )


def _limits(**kw):
    tier = GroupSearchLimits(3, 100_000, 512, 24, False, 4096, 5)
    args = dict(min_siblings=3, global_proposal_cap=4096, cohort_deadline_s=10,
                max_search_siblings=8, max_programs=48, search_tiers=(tier,))
    args.update(kw)
    return CertificationLimits(**args)


def test_atomic_cohort_rejects_a_program_that_fits_only_some_siblings():
    rows = [_row("a", 2, [1, 2], 3), _row("b", 2, [3, 4], 7),
            _row("c", 2, [5, 6], 30)]
    add = [[OP_ADD, 0, 1, 2]]
    bank = ProposalBank.from_entries([
        {"key": "a", "num_operands": 2, "programs": [add]},
        {"key": "b", "num_operands": 2, "programs": [add]},
    ])
    solver = ArithmeticSolver.from_operands(2, 3)

    result = certify_group(rows, solver, bank, _limits(search_tiers=()))

    assert result.rows == []
    assert result.audits[0]["failure_reason"] == "no_certified_program"


def test_large_group_is_not_capped_and_width_cohorts_are_independent():
    add = [[OP_ADD, 0, 1, 2]]
    mul3 = [[OP_MUL, 0, 1, 3], [OP_MUL, 3, 2, 4]]
    rows = [_row(f"a{i:02}", 2, [i + 1, i + 2], 2 * i + 3) for i in range(25)]
    rows += [_row(f"m{i}", 3, [i + 1, 2, 3], (i + 1) * 6) for i in range(3)]
    entries = [{"key": r.fiber_key, "num_operands": r.width,
                "programs": [add if r.width == 2 else mul3]} for r in rows]
    solver = ArithmeticSolver.from_operands(3, 3)

    result = certify_group(rows, solver, ProposalBank.from_entries(entries), _limits())

    assert len(result.rows) == 28
    assert {row["num_operands"] for row in result.rows} == {2, 3}
    assert all(row["n_siblings"] == (25 if row["num_operands"] == 2 else 3)
               for row in result.rows)


def test_raw_proposals_are_deduplicated_and_partial_support_is_rejected():
    add = [[OP_ADD, 0, 1, 2]]
    wrong = [[OP_MUL, 0, 1, 2]]
    entries = [
        {"key": "a", "num_operands": 2, "programs": [add, add, wrong]},
        {"key": "b", "num_operands": 2, "programs": [add, wrong]},
    ]
    bank = ProposalBank.from_entries(entries)
    rows = [_row("a", 2, [1, 2], 3), _row("b", 2, [3, 4], 7),
            _row("c", 2, [5, 6], 11)]
    solver = ArithmeticSolver.from_operands(2, 3)

    result = certify_group(rows, solver, bank, _limits(search_tiers=()))

    assert len(result.rows) == 3
    assert all(row["programs"] == [add] for row in result.rows)
    assert result.audits[0]["proposal_unique"] == 2
    assert result.audits[0]["proposal_certified"] == 1


def test_fiber_writer_deduplicates_content_keys_and_excludes_heldout(tmp_path):
    add = [[OP_ADD, 0, 1, 2]]
    rows = [
        {"fiber_key": "train", "num_operands": 2, "programs": [add], "n_classes": 1},
        {"fiber_key": "train", "num_operands": 2, "programs": [add], "n_classes": 1},
        {"fiber_key": "held", "num_operands": 2, "programs": [add], "n_classes": 1},
    ]
    path = tmp_path / "fiber.jsonl"

    count = write_fiber_cache(path, rows, heldout_keys={"held"})
    payload = [json.loads(line) for line in path.read_text().splitlines()]

    assert count == 1
    assert [row["key"] for row in payload] == ["train"]
