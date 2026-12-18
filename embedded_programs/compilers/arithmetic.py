"""Scientific-notation (mantissa + exponent) arithmetic data layer.

SCI layout constants shared by the arithmetic data pipeline, the pure-Python
``ground_truth_sci`` reference evaluator, and ``generate_expression_sci`` for
random training-sample generation. Expression ASTs (``Num``/``BinOp``) come
from :mod:`embedded_programs.compilers.ast`.

Constraints:
  - Add/sub operands must share the same exponent (enforced by generator)
  - Max 16 operands (kept manageable for role net)
  - Mantissa 1-999, exponent -3 to +3
  - Division constrained to integer mantissa quotients
"""
from __future__ import annotations

import random

from embedded_programs.compilers.ast import (
    BinOp,
    Expr,
    Num,
    collect_leaves,
)

MAX_MANTISSA_DIGITS = 9
MAX_EXPONENT_DIGITS = 9
EXPONENT_SIGN = 1
SCI_DIGITS_PER_GROUP = MAX_MANTISSA_DIGITS + MAX_EXPONENT_DIGITS + EXPONENT_SIGN
SCI_OUT_WIDTH = SCI_DIGITS_PER_GROUP
SCI_NEGATIVE_SIGN_SYMBOL = 10
EXPONENT_ABACUS_OFFSET = 20

# Max operands for sci arithmetic. Bumped from 8→16 so benchmark questions with
# long operand chains (e.g. ASDIV multi-clause word problems) reach the solver
# path instead of falling back to text-only.
SCI_MAX_OPERANDS = 16
SCI_MAX_OPS = SCI_MAX_OPERANDS - 1  # binary tree with n leaves has n-1 internal nodes

# Output widths. Arithmetic-sci adds a dedicated mantissa-sign slot on top of
# the base scientific-notation layout: mantissa digits + exponent sign +
# exponent digits.
SCI_ARITH_OUT_MANTISSA = MAX_MANTISSA_DIGITS  # 9
SCI_ARITH_OUT_EXPONENT = MAX_EXPONENT_DIGITS  # 9
ARITH_SCI_MANTISSA_SIGN = 1  # new slot for optional leading '-' on mantissa
SCI_ARITH_OUT_WIDTH = ARITH_SCI_MANTISSA_SIGN + MAX_MANTISSA_DIGITS + EXPONENT_SIGN + MAX_EXPONENT_DIGITS  # 1 + 9 + 1 + 9 = 20

# Sentinel stored in `input_vals` for padding / absent operand slots. Must be
# outside the valid signed-mantissa range so consumers can distinguish padding
# from legit negative mantissas. Chosen as -(10 ** 12) which is well beyond
# the 9-digit mantissa range and safe in int64.
ARITH_SCI_INPUT_VAL_PADDING = -(10 ** 12)

# Input position layout. Arithmetic-sci adds a mantissa-sign slot at position
# 0 of each operand group:
# [m_sign, m_digits[0..8], e_sign, e_digits[0..8]] = 20 slots per operand.
ARITH_SCI_DIGITS_PER_GROUP = ARITH_SCI_MANTISSA_SIGN + MAX_MANTISSA_DIGITS + EXPONENT_SIGN + MAX_EXPONENT_DIGITS  # 20
SCI_INPUT_POS_SIZE = SCI_MAX_OPERANDS * ARITH_SCI_DIGITS_PER_GROUP  # 16 * 20 = 320
SCI_NUM_INPUT_ROLES = SCI_INPUT_POS_SIZE + 1  # 321 (0=not input, 1-320=input roles)
SCI_NUM_OUTPUT_ROLES = SCI_ARITH_OUT_WIDTH + 1  # 21 (0=not output, 1-20=output roles)


def ground_truth_sci(ast: Expr, mantissas: list[int], exponents: list[int]) -> tuple[int, int]:
    """Pure Python reference implementation for sci arithmetic.

    Computes mantissa and exponent results by walking the AST.
    Returns (result_mantissa, result_exponent).
    """
    leaves = collect_leaves(ast)
    leaf_iter = iter(zip(mantissas, exponents))

    def _eval(node: Expr) -> tuple[int, int]:
        if isinstance(node, Num):
            return next(leaf_iter)

        left_m, left_e = _eval(node.left)
        right_m, right_e = _eval(node.right)

        if node.op == '*':
            return left_m * right_m, left_e + right_e
        elif node.op == '/':
            return left_m // right_m, left_e - right_e
        elif node.op == '+':
            assert left_e == right_e, f"Add requires same exponent: {left_e} != {right_e}"
            return left_m + right_m, left_e
        elif node.op == '-':
            assert left_e == right_e, f"Sub requires same exponent: {left_e} != {right_e}"
            return left_m - right_m, left_e
        raise ValueError(f"Unknown op: {node.op}")

    return _eval(ast)


def _random_ast_sci(
    rng: random.Random,
    n: int,
    ops_allowed: list[str] | None = None,
) -> Expr:
    """Build a random AST with n leaves."""
    if n == 1:
        return Num(0)  # placeholder, values assigned later

    split = rng.randint(1, n - 1)
    left = _random_ast_sci(rng, split, ops_allowed)
    right = _random_ast_sci(rng, n - split, ops_allowed)
    op = rng.choice(ops_allowed if ops_allowed is not None else ['+', '-', '*', '/'])
    return BinOp(op, left, right)


def _assign_values_and_exponents(
    rng: random.Random,
    ast: Expr,
) -> tuple[list[int], list[int]]:
    """Assign mantissa values and exponents to leaves, respecting constraints.

    - Mul/div: independent exponents, mantissa in [1, 999]
    - Add/sub: same exponent for both subtrees, mantissa in [0, 99]
    - Division: ensures integer mantissa quotient

    For large trees we shrink mantissa ranges so repeated multiplication
    doesn't overflow MAX_MANTISSA_DIGITS before the generator gets to validate.
    """
    leaves = collect_leaves(ast)
    n = len(leaves)
    mantissas = [0] * n
    exponents = [0] * n

    # Shrink the per-leaf mantissa range proportionally for larger trees so
    # chained multiplications stay under the 9-digit cap.
    if n <= 4:
        large_hi, small_hi = 99, 9
        addsub_hi = 99
    elif n <= 8:
        large_hi, small_hi = 20, 5
        addsub_hi = 50
    elif n <= 12:
        large_hi, small_hi = 7, 3
        addsub_hi = 25
    else:
        large_hi, small_hi = 4, 2
        addsub_hi = 15

    leaf_idx = [0]

    def _assign(node: Expr, forced_exp: int | None = None) -> tuple[int, int, int, int]:
        """Returns (first_leaf_idx, last_leaf_idx_exclusive, result_m, result_e)."""
        if isinstance(node, Num):
            idx = leaf_idx[0]
            leaf_idx[0] += 1

            if forced_exp is not None:
                exponents[idx] = forced_exp
            else:
                exponents[idx] = rng.randint(-3, 3)

            return idx, idx + 1, 0, exponents[idx]  # mantissa assigned later

        if isinstance(node, BinOp) and node.op in ('+', '-'):
            # Force same exponent for both subtrees
            if forced_exp is None:
                forced_exp = rng.randint(-3, 3)

            l_start, l_end, _, _ = _assign(node.left, forced_exp)
            r_start, r_end, _, _ = _assign(node.right, forced_exp)

            # Assign mantissas for add/sub leaves (smaller range to prevent overflow)
            for idx in range(l_start, l_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(1, addsub_hi)
            for idx in range(r_start, r_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(1, addsub_hi)

            return l_start, r_end, 0, forced_exp

        if isinstance(node, BinOp) and node.op == '/':
            l_start, l_end, _, _ = _assign(node.left, forced_exp)
            r_start, r_end, _, _ = _assign(node.right, None)

            # Ensure integer division: left_m must be divisible by right_m
            # For simplicity with multi-leaf subtrees, only constrain direct leaves
            if l_end - l_start == 1 and r_end - r_start == 1:
                divisor = rng.randint(1, small_hi)
                quotient = rng.randint(1, small_hi)
                dividend = quotient * divisor
                mantissas[l_start] = dividend
                mantissas[r_start] = divisor
            else:
                # Multi-leaf subtrees: assign reasonable values
                for idx in range(l_start, l_end):
                    if mantissas[idx] == 0:
                        mantissas[idx] = rng.randint(1, large_hi)
                for idx in range(r_start, r_end):
                    if mantissas[idx] == 0:
                        mantissas[idx] = rng.randint(1, small_hi)

            return l_start, r_end, 0, 0

        if isinstance(node, BinOp) and node.op == '*':
            l_start, l_end, _, _ = _assign(node.left, forced_exp)
            r_start, r_end, _, _ = _assign(node.right, None)

            # Assign mantissas for multiply (keep small to avoid overflow)
            for idx in range(l_start, l_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(2, max(2, large_hi))
            for idx in range(r_start, r_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(2, max(2, small_hi))

            return l_start, r_end, 0, 0

        raise ValueError(f"Unexpected node type: {node}")

    _assign(ast)

    # Fill any remaining unassigned mantissas
    for i in range(n):
        if mantissas[i] == 0:
            mantissas[i] = rng.randint(1, 99)

    return mantissas, exponents


def _tree_has_division(node: Expr) -> bool:
    if isinstance(node, Num):
        return False
    if node.op == '/':
        return True
    return _tree_has_division(node.left) or _tree_has_division(node.right)


def generate_expression_sci(
    rng: random.Random,
    num_operands: int | None = None,
    ops_allowed: list[str] | None = None,
) -> tuple[Expr, list[int], list[int], int, int]:
    """Generate a random sci-notation arithmetic expression.

    Returns (ast, mantissas, exponents, result_m, result_e).
    Retries on overflow, negative mantissa results, non-integer division.
    """
    if num_operands is None:
        # Weights for operand counts 2..16. Keep mass concentrated on 2..8 to
        # match historical curriculum; long-tail weights give some coverage to
        # 9..16 so the resized role/count heads see supervision at every slot.
        weights = [5, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        num_operands = rng.choices(range(2, 2 + len(weights)), weights=weights, k=1)[0]

    for _ in range(5000):
        ast = _random_ast_sci(rng, num_operands, ops_allowed)
        mantissas, exponents = _assign_values_and_exponents(rng, ast)

        try:
            gt_m, gt_e = ground_truth_sci(ast, mantissas, exponents)
        except (ZeroDivisionError, AssertionError):
            continue

        # Validate result. Negative mantissas are allowed for trees without
        # division (historically division paths rejected negative operands).
        has_div = _tree_has_division(ast)
        if gt_m == 0:
            continue
        if has_div and gt_m < 0:
            continue
        if abs(gt_m) >= 10**MAX_MANTISSA_DIGITS:
            continue
        if abs(gt_e) >= 10**MAX_EXPONENT_DIGITS:
            continue

        return ast, mantissas, exponents, gt_m, gt_e

    raise RuntimeError(
        f"Failed to generate valid sci expression with {num_operands} operands"
    )
