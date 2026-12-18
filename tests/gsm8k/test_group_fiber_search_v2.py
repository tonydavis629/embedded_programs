"""Executor-level contracts for sibling-vector program search."""
from __future__ import annotations

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL
from embedded_programs.gsm8k.data.fiber_search import verify_programs
from embedded_programs.gsm8k.data.group_fiber_search import (
    GroupSearchLimits,
    search_group_fiber,
)


def _execute_targets(rows_m, rows_e, program):
    width = len(rows_m[0])
    solver = ArithmeticSolver.from_operands(width, 8)
    out = []
    for ms, es in zip(rows_m, rows_e):
        expr = torch.full((1, 8, 4), -1, dtype=torch.long)
        expr[0, : len(program)] = torch.tensor(program)
        rm, re, status = solver.solve_program(
            torch.tensor([ms]), torch.tensor([es]), expr, torch.tensor([width])
        )
        assert status.item() == 0
        out.append((rm.item(), re.item()))
    return [m for m, _ in out], [e for _, e in out]


def _search(rows_m, rows_e, target_m, target_e, **overrides):
    args = dict(max_depth=4, candidate_budget=100_000, state_cap=512,
                program_cap=24, allow_reuse=False, batch_size=4096, deadline_s=10)
    args.update(overrides)
    return search_group_fiber(rows_m, rows_e, target_m, target_e,
                              GroupSearchLimits(**args))


def _all_verify(result, rows_m, rows_e, target_m, target_e):
    width = len(rows_m[0])
    solver = ArithmeticSolver.from_operands(width, 8)
    for ms, es, tm, te in zip(rows_m, rows_e, target_m, target_e):
        ok = verify_programs(
            solver,
            torch.tensor([ms]),
            torch.tensor([es]),
            width,
            result.programs,
            torch.tensor(tm),
            torch.tensor(te),
        )
        assert ok and all(ok)


def test_fixed_scale_division_is_searched_with_executor_semantics():
    rows_m = [[2, 3], [5, 7], [10, 6]]
    rows_e = [[0, 0], [0, 0], [0, 0]]
    program = [[OP_DIV, 0, 1, 2]]
    target_m, target_e = _execute_targets(rows_m, rows_e, program)

    result = _search(rows_m, rows_e, target_m, target_e, max_depth=1)

    assert program in result.programs
    _all_verify(result, rows_m, rows_e, target_m, target_e)


def test_chained_division_does_not_use_rational_inverse_arithmetic():
    rows_m = [[2, 3, 3], [7, 6, 4], [11, 7, 5]]
    rows_e = [[0, 0, 0] for _ in rows_m]
    program = [[OP_DIV, 0, 1, 3], [OP_DIV, 3, 2, 4]]
    target_m, target_e = _execute_targets(rows_m, rows_e, program)

    result = _search(rows_m, rows_e, target_m, target_e, max_depth=2)

    assert result.programs
    assert any(len(candidate) == 2 for candidate in result.programs)
    _all_verify(result, rows_m, rows_e, target_m, target_e)


def test_intermediate_states_remain_unnormalized_until_goal_comparison():
    # 5 + 5 is stored as (10, 0), while the final target is canonical (1, 1).
    rows_m = [[5, 5], [20, 30], [7, 13]]
    rows_e = [[0, 0] for _ in rows_m]
    target_m, target_e = [1, 5, 2], [1, 1, 1]

    result = _search(rows_m, rows_e, target_m, target_e, max_depth=1)

    assert [[OP_ADD, 0, 1, 2]] in result.programs
    assert result.stats["unnormalized_states_retained"] > 0


def test_consume_once_rejects_and_reuse_accepts_a_repeated_leaf_program():
    rows_m = [[3, 5], [4, 7], [8, 2]]
    rows_e = [[0, 0] for _ in rows_m]
    target_m = [14, 23, 66]
    target_e = [0, 0, 0]

    consume_once = _search(rows_m, rows_e, target_m, target_e, max_depth=2)
    reuse = _search(rows_m, rows_e, target_m, target_e, max_depth=2,
                    allow_reuse=True)

    assert not consume_once.programs
    assert any(p[0][:3] == [OP_MUL, 0, 0] for p in reuse.programs)
    _all_verify(reuse, rows_m, rows_e, target_m, target_e)


def test_budget_and_state_reservoir_are_deterministic_and_stop_deeper_levels():
    rows_m = [[2, 3, 5, 7], [11, 13, 17, 19], [23, 29, 31, 37]]
    rows_e = [[0, 0, 0, 0] for _ in rows_m]
    target_m = [29, 456, 1674]
    target_e = [0, 0, 0]

    a = _search(rows_m, rows_e, target_m, target_e, max_depth=4,
                candidate_budget=37, state_cap=2)
    b = _search(rows_m, rows_e, target_m, target_e, max_depth=4,
                candidate_budget=37, state_cap=2)

    assert a == b
    assert a.stats["candidates_evaluated"] == 37
    assert a.stats["budget_exhausted"]
    assert a.stats["completed_depths"] == [1]
    assert a.stats["states_dropped"] > 0
