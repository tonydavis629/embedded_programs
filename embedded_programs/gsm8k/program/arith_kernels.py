"""Pure ``(m, e)`` fixed-point arithmetic kernels — single source of truth.

These free functions hold the bounded SCI mantissa/exponent math shared by both
compiled solver entry points: the soft executor calls the *same* arithmetic over a
flattened ``[B, n_slots, K, ...]`` operand cross-product that the exact evaluator
calls per row, so the math is never forked. ``canonicalize`` / ``gold_mass_logprob``
live here too — the canonical value rep and the one definition of
``log P(gold | read)`` over a collided answer distribution.

Everything operates on broadcastable ``long`` tensors and uses int64 throughout
for CPU/CUDA bit parity. Division uses a fixed ``1e9`` quotient scale
(``div_m = round(left_m * 1e9 / right_m)``, ``div_e = left_e - right_e - 9``).
"""
from __future__ import annotations

import torch

from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_SUB
from embedded_programs.compilers.arithmetic_program import power_of_ten_table


FIXED_SCALE_LOG = 9
FIXED_SCALE = 10**FIXED_SCALE_LOG
MANTISSA_WORK_LIMIT = 3_000_000_000
MAX_ALIGN_UP_SHIFT = 9
MAX_POW10 = 18

# Small CPU table; ``_pow10`` moves the needed rows to the operand device.
_POW10_I64 = power_of_ten_table(MAX_POW10)


def _pow10(exponent: torch.Tensor, powers=None) -> torch.Tensor:
    """``10 ** clamp(exponent, 0, MAX_POW10)`` as int64 on the operand device."""
    idx = exponent.clamp(min=0, max=MAX_POW10).to(dtype=torch.long)
    table = _POW10_I64 if powers is None else powers
    return table.to(device=exponent.device)[idx]


def round_div_i64(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Round integer division half away from zero, matching fixed SCI readout."""
    one = torch.ones_like(denominator)
    safe_den = torch.where(denominator == 0, one, denominator)
    negative = (numerator < 0) ^ (safe_den < 0)
    abs_num = numerator.abs()
    abs_den = safe_den.abs()
    quotient = (abs_num + (abs_den // 2)) // abs_den
    return torch.where(negative, -quotient, quotient)


def normalize_for_work(
    mantissa: torch.Tensor,
    exponent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound local mantissas before risky int64 multiply/scale operations."""
    m = mantissa
    e = exponent
    ten = torch.full_like(m, 10)
    for _ in range(MAX_POW10):
        too_large = m.abs() > MANTISSA_WORK_LIMIT
        m = torch.where(too_large, round_div_i64(m, ten), m)
        e = torch.where(too_large, e + 1, e)
    return m, e


def shift_to_exponent(
    mantissa: torch.Tensor,
    exponent: torch.Tensor,
    target_exponent: torch.Tensor,
    *, powers=None,
) -> torch.Tensor:
    """Represent ``mantissa * 10**exponent`` at ``target_exponent``."""
    up_shift = (exponent - target_exponent).clamp(min=0, max=MAX_POW10)
    down_shift = (target_exponent - exponent).clamp(min=0, max=MAX_POW10)
    shifted_up = mantissa * _pow10(up_shift, powers)
    shifted_down = round_div_i64(mantissa, _pow10(down_shift, powers))
    return torch.where(exponent >= target_exponent, shifted_up, shifted_down)


def apply_binop(
    op: torch.Tensor,
    left_m: torch.Tensor,
    left_e: torch.Tensor,
    right_m: torch.Tensor,
    right_e: torch.Tensor,
    *, powers=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply ADD/SUB/MUL/DIV elementwise to ``(m, e)`` operands.

    ``op`` is a long tensor of op codes (``OP_ADD..OP_DIV``) broadcastable with the
    operands. Operands are first ``normalize_for_work``-bounded (matching the ALTA
    solver), then the four ops are computed and selected by ``op``. Returns
    ``(new_m, new_e, divzero)`` where ``divzero`` is the ``op==DIV & right_m==0``
    mask (with ``new_m`` zeroed there, mirroring the solver).
    """
    # Preserve the established add/sub/mul state representation. Division alone needs
    # canonical operands: otherwise consuming fixed-scale (2e9, -9) as a divisor makes
    # 10 / (6 / 3) evaluate to 10 instead of 5.
    div_left_m, div_left_e = canonicalize(left_m, left_e)
    div_right_m, div_right_e = canonicalize(right_m, right_e)
    div_left_m, div_left_e = normalize_for_work(div_left_m, div_left_e)
    div_right_m, div_right_e = normalize_for_work(div_right_m, div_right_e)
    left_m, left_e = normalize_for_work(left_m, left_e)
    right_m, right_e = normalize_for_work(right_m, right_e)

    min_e = torch.minimum(left_e, right_e)
    max_e = torch.maximum(left_e, right_e)
    common_e = torch.maximum(min_e, max_e - MAX_ALIGN_UP_SHIFT)
    left_aligned = shift_to_exponent(left_m, left_e, common_e, powers=powers)
    right_aligned = shift_to_exponent(right_m, right_e, common_e, powers=powers)

    add_m = left_aligned + right_aligned
    sub_m = left_aligned - right_aligned
    mul_m = left_m * right_m
    div_den = torch.where(div_right_m == 0, torch.ones_like(div_right_m), div_right_m)
    div_m = round_div_i64(div_left_m * FIXED_SCALE, div_den)

    add_e = common_e
    sub_e = common_e
    mul_e = left_e + right_e
    div_e = div_left_e - div_right_e - FIXED_SCALE_LOG

    is_add = op == OP_ADD
    is_sub = op == OP_SUB
    is_mul = op == OP_MUL
    is_div = op == OP_DIV

    new_m = torch.where(
        is_add,
        add_m,
        torch.where(is_sub, sub_m, torch.where(is_mul, mul_m, div_m)),
    )
    new_e = torch.where(
        is_add,
        add_e,
        torch.where(is_sub, sub_e, torch.where(is_mul, mul_e, div_e)),
    )
    divzero = is_div & (div_right_m == 0)
    new_m = torch.where(divzero, torch.zeros_like(new_m), new_m)
    return new_m, new_e, divzero


def canonicalize(m: torch.Tensor, e: torch.Tensor):
    """Strip trailing zeros so ``(m, e)`` is the canonical rep of its value.

    The executor keeps values un-normalized (``8+2 -> (10, 0)``), but gold answers
    are canonical (``10 -> (1, 1)`` via ``value_to_sci_components``). Canonicalizing
    here makes same-value hypotheses collide (mass concentrates on the value) and
    lets exact ``(m, e)`` gold-matching in the answer CE actually fire. Value-
    preserving, so it does not change any decoded result.
    """
    for _ in range(18):
        strip = (m % 10 == 0) & (m != 0)
        m = torch.where(strip, m // 10, m)
        e = torch.where(strip, e + 1, e)
    # Every scaled zero is the same observable answer and must share its mass.
    return m, torch.where(m == 0, torch.zeros_like(e), e)


def gold_mass_logprob(ans_m, ans_e, ans_p, gold_m, gold_e, *, failure_p=None) -> torch.Tensor:
    """log of gold's share of the (collided) answer mass ``[B]``.

    The one definition of ``log P(gold | read)``: the answer CE (solver readout) and the
    blame diagnostic (capabilities) both use it. ``gold_m/gold_e`` must be canonical."""
    tiny = torch.finfo(ans_p.dtype).tiny
    total = ans_p.sum(-1)
    if failure_p is not None:
        total = total + failure_p
    total = total.clamp_min(tiny)
    is_gold = (ans_m == gold_m.unsqueeze(-1)) & (ans_e == gold_e.unsqueeze(-1))
    gold_mass = (ans_p * is_gold.to(ans_p.dtype)).sum(-1)
    # A fixed 1e-12 probability floor erased gradients for small but present answers.
    # Subtract logs to keep those paths trainable. Truly absent answers get a finite
    # sentinel with zero gradient, without rewarding a reduction in total support mass.
    present = gold_mass > 0
    logprob = gold_mass.clamp_min(tiny).log() - total.log()
    return torch.where(present, logprob, torch.full_like(logprob, tiny).log())


__all__ = [
    "FIXED_SCALE",
    "FIXED_SCALE_LOG",
    "MANTISSA_WORK_LIMIT",
    "MAX_ALIGN_UP_SHIFT",
    "MAX_POW10",
    "apply_binop",
    "canonicalize",
    "gold_mass_logprob",
    "normalize_for_work",
    "round_div_i64",
    "shift_to_exponent",
]
