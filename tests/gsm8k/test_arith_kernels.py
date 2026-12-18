from __future__ import annotations

from decimal import Decimal
import random

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import (
    ArithmeticSolver,
)
from embedded_programs.gsm8k.program.arith_kernels import (
    apply_binop,
    normalize_for_work,
    round_div_i64,
    shift_to_exponent,
)
from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_NOP, OP_SUB
from embedded_programs.compilers.arithmetic import SCI_MAX_OPERANDS, SCI_MAX_OPS

_OPS = [OP_ADD, OP_SUB, OP_MUL, OP_DIV]


def _numeric(m: int, e: int) -> Decimal:
    return Decimal(int(m)).scaleb(int(e))


def _solver_binop(op: int, lm: int, le: int, rm: int, re: int) -> tuple[int, int, int]:
    """One-op program through the canonical ALTA solver — the scalar oracle."""
    solver = ArithmeticSolver.from_operands(max_operands=SCI_MAX_OPERANDS, max_ops=SCI_MAX_OPS)
    operand_m = torch.zeros(1, SCI_MAX_OPERANDS, dtype=torch.long)
    operand_e = torch.zeros(1, SCI_MAX_OPERANDS, dtype=torch.long)
    operand_m[0, 0], operand_e[0, 0] = lm, le
    operand_m[0, 1], operand_e[0, 1] = rm, re
    ops = torch.full((1, SCI_MAX_OPS, 4), OP_NOP, dtype=torch.long)
    ops[0, 0] = torch.tensor([op, 0, 1, 2])
    rm_, re_, status = solver.solve_program(operand_m, operand_e, ops, torch.tensor([2]))
    return int(rm_[0]), int(re_[0]), int(status[0])


def test_round_div_half_away_from_zero() -> None:
    num = torch.tensor([7, -7, 5, -5, 10, 0])
    den = torch.tensor([2, 2, 2, 2, 5, 3])
    out = round_div_i64(num, den).tolist()
    assert out == [4, -4, 3, -3, 2, 0]


def test_apply_binop_matches_solver_oracle_over_grid() -> None:
    """apply_binop over a batched grid equals the canonical solver per element."""
    rng = random.Random(1234)
    cases: list[tuple[int, int, int, int, int]] = []
    for _ in range(200):
        op = rng.choice(_OPS)
        lm = rng.choice([-99, -7, -1, 1, 3, 12, 87, 500, 999_999])
        rm = rng.choice([-50, -3, 0, 1, 2, 9, 64, 7777])
        le = rng.randint(-4, 4)
        re = rng.randint(-4, 4)
        cases.append((op, lm, le, rm, re))

    op = torch.tensor([c[0] for c in cases])
    lm = torch.tensor([c[1] for c in cases])
    le = torch.tensor([c[2] for c in cases])
    rm = torch.tensor([c[3] for c in cases])
    re = torch.tensor([c[4] for c in cases])

    new_m, new_e, divzero = apply_binop(op, lm, le, rm, re)

    for i, (o, a, b, c, d) in enumerate(cases):
        om, oe, status = _solver_binop(o, a, b, c, d)
        is_divzero = bool(o == OP_DIV and c == 0)
        assert bool(divzero[i]) == is_divzero
        if is_divzero:
            continue
        # Solver leaves the result unnormalized; compare by decoded value.
        assert _numeric(int(new_m[i]), int(new_e[i])) == _numeric(om, oe)


def test_apply_binop_broadcasts_over_leading_dims() -> None:
    """Batched [A, B] cross-product equals the element-wise scalar computation."""
    lm = torch.tensor([2, 3, 5]).view(3, 1)
    le = torch.tensor([0, 1, -1]).view(3, 1)
    rm = torch.tensor([7, 4]).view(1, 2)
    re = torch.tensor([0, 2]).view(1, 2)
    op = torch.full((3, 2), OP_MUL)

    grid_m, grid_e, _ = apply_binop(op, lm, le, rm, re)
    assert grid_m.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            sm, se, _ = apply_binop(
                torch.tensor(OP_MUL),
                lm[i, 0], le[i, 0], rm[0, j], re[0, j],
            )
            assert _numeric(int(grid_m[i, j]), int(grid_e[i, j])) == _numeric(int(sm), int(se))


def test_division_uses_fixed_1e9_scale() -> None:
    # 1 / 3 -> mantissa 333333333, exponent -9 (the fixed 1e9 quotient scale).
    new_m, new_e, divzero = apply_binop(
        torch.tensor(OP_DIV), torch.tensor(1), torch.tensor(0),
        torch.tensor(3), torch.tensor(0),
    )
    assert not bool(divzero)
    assert int(new_m) == 333_333_333
    assert int(new_e) == -9


def test_nested_division_is_invariant_to_the_intermediate_representation() -> None:
    """10 / (6 / 3) is 5 even though the inner division is stored at fixed scale."""
    inner_m, inner_e, _ = apply_binop(
        torch.tensor(OP_DIV), torch.tensor(6), torch.tensor(0),
        torch.tensor(3), torch.tensor(0))
    got_m, got_e, _ = apply_binop(
        torch.tensor(OP_DIV), torch.tensor(1), torch.tensor(1), inner_m, inner_e)
    assert _numeric(int(got_m), int(got_e)) == Decimal(5)


def test_normalize_and_shift_round_trip_value() -> None:
    m = torch.tensor([12_345_678_900])
    e = torch.tensor([0])
    nm, ne = normalize_for_work(m, e)
    assert nm.abs().max() <= 3_000_000_000
    assert _numeric(int(nm), int(ne)) == _numeric(int(m), int(e))
    # shift to a lower exponent multiplies the mantissa by the right power of ten.
    shifted = shift_to_exponent(torch.tensor([5]), torch.tensor([3]), torch.tensor([1]))
    assert int(shifted) == 500
