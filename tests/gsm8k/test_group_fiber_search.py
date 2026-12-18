"""Behavioral tests for multi-example answer-fiber certification."""
import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.compilers._ops import OP_ADD, OP_MUL, OP_NOP
from embedded_programs.gsm8k.data.fiber_search import verify_programs
from embedded_programs.gsm8k.data.group_fiber_search import (
    GroupSearchLimits,
    search_group_fiber,
)


def _search(rows, targets, **kwargs):
    limits = GroupSearchLimits(
        max_depth=kwargs.get("max_depth", 8),
        candidate_budget=kwargs.get("budget", 500_000),
        state_cap=kwargs.get("state_cap", 512),
        program_cap=kwargs.get("cap", 64),
        allow_reuse=kwargs.get("allow_reuse", False),
        batch_size=4096,
        deadline_s=10,
    )
    return search_group_fiber(rows, [[0] * len(row) for row in rows],
                              targets, [0] * len(targets), limits)


def _run(program, values, target):
    max_ops = 8
    solver = ArithmeticSolver.from_operands(len(values), max_ops)
    ms = torch.tensor([[int(v) for v in values] + [0] * max_ops])
    es = torch.zeros_like(ms)
    return verify_programs(
        solver, ms, es, len(values), [program], torch.tensor(int(target)), torch.tensor(0)
    )[0]


def test_group_search_recovers_shared_program_instead_of_row_coincidences():
    rows = [
        [2, 3, 5, 7, 101],
        [4, 6, 3, 8, 103],
        [9, 2, 7, 5, 107],
    ]
    # (a*b) + (c*d); the last value is an irrelevant distractor.
    targets = [r[0] * r[1] + r[2] * r[3] for r in rows]
    result = _search(rows, targets, max_depth=3, budget=100_000, cap=8)

    assert result.programs
    assert any(all(_run(p, row, target) for row, target in zip(rows, targets))
               for p in result.programs)
    assert min(map(len, result.programs)) == 3


def test_group_search_is_depth_balanced_not_first_hit_capped():
    rows = [
        [2, 3, 5, 7],
        [4, 6, 8, 9],
        [7, 2, 9, 3],
    ]
    targets = [r[0] * r[1] + r[2] * r[3] for r in rows]
    result = _search(rows, targets, max_depth=3, budget=100_000, cap=1)

    assert len(result.programs) == 1
    assert len(result.programs[0]) == 3
    assert all(_run(result.programs[0], row, target)
               for row, target in zip(rows, targets))


def test_group_search_allows_reusing_a_leaf():
    rows = [
        [3, 5],
        [4, 7],
        [8, 2],
    ]
    targets = [r[0] * r[0] + r[1] for r in rows]
    result = _search(rows, targets, max_depth=2, budget=50_000, cap=8,
                     allow_reuse=True)

    assert result.programs
    assert any(p[0][:3] == [OP_MUL, 0, 0] for p in result.programs)


def test_group_search_can_use_a_shared_constant_leaf():
    rows = [
        [10, 3, 2],
        [15, 4, 2],
        [21, 8, 2],
    ]
    targets = [r[0] * r[2] + r[1] for r in rows]
    result = _search(rows, targets, max_depth=2, budget=50_000, cap=8)

    assert result.programs
    assert any(any(row[0] == OP_MUL and 2 in row[1:3] for row in p)
               for p in result.programs)


def test_group_program_padding_stays_executor_compatible():
    rows = [[3, 4], [5, 7]]
    targets = [7, 12]
    program = _search(rows, targets, max_depth=1).programs[0]
    padded = program + [[OP_NOP, -1, -1, -1]]

    assert _run(padded, rows[0], targets[0])
    assert program == [[OP_ADD, 0, 1, 2]]
