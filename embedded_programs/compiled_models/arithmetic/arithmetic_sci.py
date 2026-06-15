"""
Arithmetic expression compilation to NumericalProgram with scientific notation
(mantissa + exponent) dual-track arithmetic.

Reuses the AST types (Num, BinOp, Expr) and shunting-yard parser from
arithmetic.py. The ArithmeticSciExpressionCompiler walks the AST and emits
dual-track NumericalProgram instructions:
  - Mantissa track: products, reciprocals, linear (same as integer arithmetic)
  - Exponent track: linear sums/differences

Constraints:
  - Add/sub operands must share the same exponent (enforced by generator)
  - Max 8 operands (kept manageable for role net)
  - Mantissa 1-999, exponent -3 to +3
  - Division constrained to integer mantissa quotients
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Expr,
    Num,
    collect_leaves,
    evaluate_ast,
    parse_expression,
    _count_ops,
)
from embedded_programs.compilers.numerical import NumericalProgram
from embedded_programs.compiled_models.physics.physics import (
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    EXPONENT_SIGN,
    SCI_DIGITS_PER_GROUP,
    SCI_OUT_WIDTH,
)

# Max operands for sci arithmetic (kept smaller than integer arithmetic's 20)
SCI_MAX_OPERANDS = 8
SCI_MAX_OPS = SCI_MAX_OPERANDS - 1  # binary tree with n leaves has n-1 internal nodes

# Output widths (same as physics sci)
SCI_ARITH_OUT_MANTISSA = MAX_MANTISSA_DIGITS  # 9
SCI_ARITH_OUT_EXPONENT = MAX_EXPONENT_DIGITS  # 9
SCI_ARITH_OUT_WIDTH = SCI_OUT_WIDTH  # 19 = 9 + 1 + 9

# Input position layout
SCI_INPUT_POS_SIZE = SCI_MAX_OPERANDS * SCI_DIGITS_PER_GROUP  # 8 * 19 = 152
SCI_NUM_INPUT_ROLES = SCI_INPUT_POS_SIZE + 1  # 153 (0=not input, 1-152=input roles)
SCI_NUM_OUTPUT_ROLES = SCI_OUT_WIDTH + 1  # 20 (0=not output, 1-19=output roles)


class ArithmeticSciExpressionCompiler:
    """Compiles an arithmetic AST into a dual-track NumericalProgram.

    Mantissa track handles products/reciprocals/linear ops.
    Exponent track handles linear addition/subtraction.
    """

    def __init__(self, ast: Expr):
        self.ast = ast
        self.leaves = collect_leaves(ast)
        self.n_inputs = len(self.leaves)
        self._var_counter = 0
        self._div_counter = 0
        self._needs_one = False

    def _fresh_var(self, prefix: str = "t") -> str:
        name = f"{prefix}{self._var_counter}"
        self._var_counter += 1
        return name

    def compile(self) -> tuple[NumericalProgram, str, str, dict]:
        """Compile AST to NumericalProgram.

        Returns (program, result_m_var, result_e_var, info_dict).
        """
        p = NumericalProgram()

        # Create dual inputs for each leaf
        input_names = []
        for i in range(self.n_inputs):
            input_names.append(f"x{i}_m")  # mantissa
            input_names.append(f"x{i}_e")  # exponent

        self._scan_for_division(self.ast)
        if self._needs_one:
            input_names.append("one_m")

        p.input(*input_names)

        all_outputs: list[str] = []
        all_flags: list[str] = []
        flag_chain: list[tuple[str, str]] = []
        flag_deps: list[tuple[list[str], str]] = []

        result_m, result_e = self._compile_node(
            self.ast, p, all_outputs, all_flags, flag_chain, flag_deps
        )

        p.output(*all_outputs)
        p.known_flag(*all_flags)

        for out_name in all_outputs:
            flag_name = f"k_{out_name}"
            if flag_name in all_flags:
                p.output_requires(out_name, flag_name)

        for ant, con in flag_chain:
            p.flag_implication(ant, con)
        for ants, con in flag_deps:
            if len(ants) == 1:
                p.flag_implication(ants[0], con)
            else:
                p.flag_conjunction(ants, con)

        max_iters = self._estimate_iterations()
        compiled = p.compile(max_iterations=max_iters)

        return p, result_m, result_e, {
            "input_names": input_names,
            "result_m_var": result_m,
            "result_e_var": result_e,
            "max_iterations": max_iters,
            "compiled": compiled,
        }

    def _scan_for_division(self, node: Expr):
        if isinstance(node, Num):
            return
        if node.op == '/':
            self._needs_one = True
        self._scan_for_division(node.left)
        self._scan_for_division(node.right)

    def _estimate_iterations(self) -> int:
        depth = self._count_flag_depth(self.ast)
        return max(10, depth + 5)

    def _count_flag_depth(self, node: Expr) -> int:
        if isinstance(node, Num):
            return 0
        left_depth = self._count_flag_depth(node.left)
        right_depth = self._count_flag_depth(node.right)
        dep_depth = max(left_depth, right_depth)
        if node.op == '/':
            return dep_depth + 12  # Newton-Raphson chain
        return dep_depth + 1

    def _compile_node(
        self,
        node: Expr,
        p: NumericalProgram,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
        _leaf_idx: list | None = None,
    ) -> tuple[str, str]:
        """Recursively compile a node, returning (mantissa_var, exponent_var)."""
        if _leaf_idx is None:
            _leaf_idx = [0]

        if isinstance(node, Num):
            idx = _leaf_idx[0]
            _leaf_idx[0] += 1
            return f"x{idx}_m", f"x{idx}_e"

        left_m, left_e = self._compile_node(
            node.left, p, all_outputs, all_flags, flag_chain, flag_deps, _leaf_idx
        )
        right_m, right_e = self._compile_node(
            node.right, p, all_outputs, all_flags, flag_chain, flag_deps, _leaf_idx
        )

        left_m_flag = f"k_{left_m}" if not left_m.startswith("x") else None
        right_m_flag = f"k_{right_m}" if not right_m.startswith("x") else None

        if node.op == '*':
            return self._compile_multiply(
                left_m, left_e, right_m, right_e,
                left_m_flag, right_m_flag,
                p, all_outputs, all_flags, flag_chain, flag_deps,
            )
        elif node.op == '/':
            return self._compile_division(
                left_m, left_e, right_m, right_e,
                left_m_flag, right_m_flag,
                p, all_outputs, all_flags, flag_chain, flag_deps,
            )
        elif node.op in ('+', '-'):
            return self._compile_add_sub(
                node.op, left_m, left_e, right_m, right_e,
                left_m_flag, right_m_flag,
                p, all_outputs, all_flags, flag_chain, flag_deps,
            )

        raise ValueError(f"Unknown op: {node.op}")

    def _ensure_always_flag(self, all_flags: list[str], flag_chain: list[tuple[str, str]]):
        if "k_always" not in all_flags:
            all_flags.insert(0, "k_always")

    def _compile_multiply(
        self,
        left_m: str, left_e: str, right_m: str, right_e: str,
        left_m_flag: str | None, right_m_flag: str | None,
        p: NumericalProgram,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
    ) -> tuple[str, str]:
        target_m = self._fresh_var("t") + "_m"
        target_e = self._fresh_var("t") + "_e"
        flag_m = f"k_{target_m}"
        flag_e = f"k_{target_e}"

        all_outputs.extend([target_m, target_e])
        all_flags.extend([flag_m, flag_e])

        # Mantissa: product
        p.product(left_m, right_m, to_output=[(target_m, 1.0)])

        # Exponent: linear sum
        p.linear(left_e, target_e, 1.0)
        p.linear(right_e, target_e, 1.0)

        dep_flags = [f for f in [left_m_flag, right_m_flag] if f is not None]
        if dep_flags:
            flag_deps.append((dep_flags, flag_m))
            flag_deps.append((dep_flags, flag_e))
        else:
            self._ensure_always_flag(all_flags, flag_chain)
            flag_chain.append(("k_always", flag_m))
            flag_chain.append(("k_always", flag_e))

        return target_m, target_e

    def _compile_add_sub(
        self,
        op: str,
        left_m: str, left_e: str, right_m: str, right_e: str,
        left_m_flag: str | None, right_m_flag: str | None,
        p: NumericalProgram,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
    ) -> tuple[str, str]:
        target_m = self._fresh_var("t") + "_m"
        target_e = self._fresh_var("t") + "_e"
        flag_m = f"k_{target_m}"
        flag_e = f"k_{target_e}"

        all_outputs.extend([target_m, target_e])
        all_flags.extend([flag_m, flag_e])

        # Mantissa: linear add/sub
        p.linear(left_m, target_m, 1.0)
        p.linear(right_m, target_m, -1.0 if op == '-' else 1.0)

        # Exponent: passthrough (same exponent enforced by generator)
        p.linear(left_e, target_e, 1.0)

        dep_flags = [f for f in [left_m_flag, right_m_flag] if f is not None]
        if dep_flags:
            flag_deps.append((dep_flags, flag_m))
            flag_deps.append((dep_flags, flag_e))
        else:
            self._ensure_always_flag(all_flags, flag_chain)
            flag_chain.append(("k_always", flag_m))
            flag_chain.append(("k_always", flag_e))

        return target_m, target_e

    def _compile_division(
        self,
        left_m: str, left_e: str, right_m: str, right_e: str,
        left_m_flag: str | None, right_m_flag: str | None,
        p: NumericalProgram,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
    ) -> tuple[str, str]:
        """Newton-Raphson reciprocal on mantissa, linear subtraction on exponent."""
        i = self._div_counter
        self._div_counter += 1

        # Mantissa division via Newton-Raphson reciprocal
        seed = f"seed_{i}_m"
        bx0 = f"bx0_{i}_m"
        r0 = f"r0_{i}_m"
        x1 = f"x1_{i}_m"
        bx1 = f"bx1_{i}_m"
        r1 = f"r1_{i}_m"
        x2 = f"x2_{i}_m"
        bx2 = f"bx2_{i}_m"
        r2 = f"r2_{i}_m"
        recip = f"recip_{i}_m"
        quot_m = f"quot_{i}_m"

        # Exponent output
        quot_e = f"quot_{i}_e"

        nr_vars = [seed, bx0, r0, x1, bx1, r1, x2, bx2, r2, recip, quot_m]
        nr_flags = [f"k_{v}" for v in nr_vars]

        all_outputs.extend(nr_vars + [quot_e])
        all_flags.extend(nr_flags + [f"k_{quot_e}"])

        # Mantissa: Newton-Raphson reciprocal of right_m, multiply by left_m
        p.reciprocal_seed(right_m, seed, lo=1.0, hi=999.0, n_segments=256)

        p.product(right_m, seed, to_output=[(bx0, 1.0)])
        p.linear("one_m", r0, 2.0)
        p.linear(bx0, r0, -1.0)
        p.product(seed, r0, to_output=[(x1, 1.0)])
        p.product(right_m, x1, to_output=[(bx1, 1.0)])
        p.linear("one_m", r1, 2.0)
        p.linear(bx1, r1, -1.0)
        p.product(x1, r1, to_output=[(x2, 1.0)])
        p.product(right_m, x2, to_output=[(bx2, 1.0)])
        p.linear("one_m", r2, 2.0)
        p.linear(bx2, r2, -1.0)
        p.product(x2, r2, to_output=[(recip, 1.0)])
        p.product(left_m, recip, to_output=[(quot_m, 1.0)])

        # Exponent: linear subtraction
        p.linear(left_e, quot_e, 1.0)
        p.linear(right_e, quot_e, -1.0)

        # Flag chain for mantissa (Newton-Raphson)
        dep_flags = [f for f in [left_m_flag, right_m_flag] if f is not None]
        if dep_flags:
            flag_deps.append((dep_flags, f"k_{seed}"))
        else:
            self._ensure_always_flag(all_flags, flag_chain)
            flag_chain.append(("k_always", f"k_{seed}"))

        flag_chain.append((f"k_{seed}", f"k_{bx0}"))
        flag_chain.append((f"k_{bx0}", f"k_{r0}"))
        flag_chain.append((f"k_{r0}", f"k_{x1}"))
        flag_chain.append((f"k_{x1}", f"k_{bx1}"))
        flag_chain.append((f"k_{bx1}", f"k_{r1}"))
        flag_chain.append((f"k_{r1}", f"k_{x2}"))
        flag_chain.append((f"k_{x2}", f"k_{bx2}"))
        flag_chain.append((f"k_{bx2}", f"k_{r2}"))
        flag_chain.append((f"k_{r2}", f"k_{recip}"))
        flag_chain.append((f"k_{recip}", f"k_{quot_m}"))

        # Exponent fires immediately from dependencies (or always)
        if dep_flags:
            flag_deps.append((dep_flags, f"k_{quot_e}"))
        else:
            flag_chain.append(("k_always", f"k_{quot_e}"))

        return quot_m, quot_e


def compile_and_run_sci(ast: Expr, mantissas: list[int], exponents: list[int]) -> tuple[int, int]:
    """Compile an AST and run it with given mantissa/exponent inputs.

    Returns (result_mantissa, result_exponent).
    """
    compiler = ArithmeticSciExpressionCompiler(ast)
    _, result_m_var, result_e_var, info = compiler.compile()
    compiled = info["compiled"]
    dm = compiled.layout["dim_map"]

    leaves = collect_leaves(ast)
    x = np.zeros(compiled.d_model)

    for i, (leaf, m, e) in enumerate(zip(leaves, mantissas, exponents)):
        x[dm[f"x{i}_m"]] = float(m)
        x[dm[f"x{i}_e"]] = float(e)

    if "one_m" in dm:
        x[dm["one_m"]] = 1.0
    if "k_always" in dm:
        x[dm["k_always"]] = 1.0

    state, iters = compiled.forward(x)
    raw_m = state[dm[result_m_var]]
    raw_e = state[dm[result_e_var]]
    return int(round(raw_m)), int(round(raw_e))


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
    """
    leaves = collect_leaves(ast)
    n = len(leaves)
    mantissas = [0] * n
    exponents = [0] * n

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
                    mantissas[idx] = rng.randint(1, 99)
            for idx in range(r_start, r_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(1, 99)

            return l_start, r_end, 0, forced_exp

        if isinstance(node, BinOp) and node.op == '/':
            l_start, l_end, _, _ = _assign(node.left, forced_exp)
            r_start, r_end, _, _ = _assign(node.right, None)

            # Ensure integer division: left_m must be divisible by right_m
            # For simplicity with multi-leaf subtrees, only constrain direct leaves
            if l_end - l_start == 1 and r_end - r_start == 1:
                divisor = rng.randint(1, 99)
                quotient = rng.randint(1, 9)
                dividend = quotient * divisor
                if dividend > 999:
                    divisor = rng.randint(1, 9)
                    quotient = rng.randint(1, 99)
                    dividend = quotient * divisor
                mantissas[l_start] = dividend
                mantissas[r_start] = divisor
            else:
                # Multi-leaf subtrees: assign reasonable values
                for idx in range(l_start, l_end):
                    if mantissas[idx] == 0:
                        mantissas[idx] = rng.randint(1, 999)
                for idx in range(r_start, r_end):
                    if mantissas[idx] == 0:
                        mantissas[idx] = rng.randint(1, 99)

            return l_start, r_end, 0, 0

        if isinstance(node, BinOp) and node.op == '*':
            l_start, l_end, _, _ = _assign(node.left, forced_exp)
            r_start, r_end, _, _ = _assign(node.right, None)

            # Assign mantissas for multiply (keep small to avoid overflow)
            for idx in range(l_start, l_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(2, 99)
            for idx in range(r_start, r_end):
                if mantissas[idx] == 0:
                    mantissas[idx] = rng.randint(2, 9)

            return l_start, r_end, 0, 0

        raise ValueError(f"Unexpected node type: {node}")

    _assign(ast)

    # Fill any remaining unassigned mantissas
    for i in range(n):
        if mantissas[i] == 0:
            mantissas[i] = rng.randint(1, 99)

    return mantissas, exponents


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
        weights = [5, 5, 4, 3, 2, 1, 1]
        num_operands = rng.choices(range(2, 2 + len(weights)), weights=weights, k=1)[0]

    for _ in range(1000):
        ast = _random_ast_sci(rng, num_operands, ops_allowed)
        mantissas, exponents = _assign_values_and_exponents(rng, ast)

        try:
            gt_m, gt_e = ground_truth_sci(ast, mantissas, exponents)
        except (ZeroDivisionError, AssertionError):
            continue

        # Validate result
        if gt_m <= 0:
            continue
        if gt_m >= 10**MAX_MANTISSA_DIGITS:
            continue
        if abs(gt_e) >= 10**MAX_EXPONENT_DIGITS:
            continue

        # Verify compiled version matches
        try:
            comp_m, comp_e = compile_and_run_sci(ast, mantissas, exponents)
        except Exception:
            continue

        if comp_m != gt_m or comp_e != gt_e:
            continue

        return ast, mantissas, exponents, gt_m, gt_e

    raise RuntimeError(
        f"Failed to generate valid sci expression with {num_operands} operands"
    )
