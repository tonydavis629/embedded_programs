"""
Arithmetic expression parsing and compilation to NumericalProgram.

Provides a tokenizer, a shunting-yard parser that builds an AST of Num/BinOp
nodes, and ArithmeticExpressionCompiler which walks that AST and emits
NumericalProgram instructions.  Division is handled via a three-step
Newton-Raphson reciprocal with a piecewise-linear seed approximation.
Also exposes generate_expression() for random training-sample generation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from embedded_programs.compilers.numerical import NumericalProgram

OUT_WIDTH = 7


@dataclass
class Num:
    value: int


@dataclass
class BinOp:
    op: str
    left: Num | BinOp
    right: Num | BinOp


Expr = Num | BinOp


def parse_expression(tokens: list[str]) -> Expr:
    """Parse a flat token list into an AST using the shunting-yard algorithm.

    Operators +, -, *, / are handled with standard left-to-right associativity
    and precedence (* and / bind tighter than + and -).  Parentheses are
    consumed and used only to control grouping; they do not appear in the
    returned AST.
    """
    output: list[Expr] = []
    ops: list[str] = []
    precedence = {'+': 1, '-': 1, '*': 2, '/': 2}

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == '(':
            ops.append(tok)
        elif tok == ')':
            while ops and ops[-1] != '(':
                _apply(output, ops)
            if ops:
                ops.pop()
        elif tok in precedence:
            while (ops and ops[-1] != '(' and
                   ops[-1] in precedence and
                   precedence[ops[-1]] >= precedence[tok]):
                _apply(output, ops)
            ops.append(tok)
        else:
            output.append(Num(int(tok)))
        i += 1

    while ops:
        _apply(output, ops)

    return output[0]


def _apply(output: list[Expr], ops: list[str]):
    op = ops.pop()
    right = output.pop()
    left = output.pop()
    output.append(BinOp(op, left, right))


def tokenize_expression(text: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c in '()+-*/':
            tokens.append(c)
            i += 1
        elif c.isdigit():
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            tokens.append(text[i:j])
            i = j
        else:
            i += 1
    return tokens


def parse(text: str) -> Expr:
    return parse_expression(tokenize_expression(text))


def evaluate_ast(node: Expr) -> float:
    if isinstance(node, Num):
        return float(node.value)
    left = evaluate_ast(node.left)
    right = evaluate_ast(node.right)
    if node.op == '+':
        return left + right
    if node.op == '-':
        return left - right
    if node.op == '*':
        return left * right
    if node.op == '/':
        return left / right
    raise ValueError(f"Unknown op: {node.op}")


def ast_to_string(node: Expr, pad_width: int = 2) -> str:
    if isinstance(node, Num):
        return f"{node.value:0{pad_width}d}"
    left_str = ast_to_string(node.left, pad_width)
    right_str = ast_to_string(node.right, pad_width)
    return f"{left_str} {node.op} {right_str}"


def collect_leaves(node: Expr) -> list[Num]:
    if isinstance(node, Num):
        return [node]
    return collect_leaves(node.left) + collect_leaves(node.right)


def _count_ops(node: Expr) -> int:
    if isinstance(node, Num):
        return 0
    return 1 + _count_ops(node.left) + _count_ops(node.right)


class ArithmeticExpressionCompiler:
    """Compiles an arithmetic AST into a NumericalProgram.

    Walks the AST recursively, emitting linear and product instructions for
    +, -, and * nodes, and a chained Newton-Raphson reciprocal sub-program for
    / nodes.  Flag implications are recorded so the NumericalProgram scheduler
    can execute instructions in dependency order.
    """

    def __init__(self, ast: Expr):
        self.ast = ast
        self.leaves = collect_leaves(ast)
        self.n_inputs = len(self.leaves)
        self._var_counter = 0
        self._div_counter = 0
        self._input_names: list[str] = []
        self._output_names: list[str] = []
        self._flag_names: list[str] = []
        self._needs_one = False
        self._has_division = False

    def _fresh_var(self, prefix: str = "t") -> str:
        name = f"{prefix}{self._var_counter}"
        self._var_counter += 1
        return name

    def compile(self) -> tuple[NumericalProgram, str, dict]:
        p = NumericalProgram()

        input_names = []
        for i in range(self.n_inputs):
            name = f"x{i}"
            input_names.append(name)
        self._input_names = input_names

        self._scan_for_division(self.ast)

        if self._needs_one:
            input_names.append("one")
        p.input(*input_names)

        all_outputs = []
        all_flags = []

        leaf_idx = [0]
        def get_leaf_name(node: Expr) -> str:
            if isinstance(node, Num):
                name = input_names[leaf_idx[0]]
                leaf_idx[0] += 1
                return name
            return None

        var_map: dict[int, str] = {}
        flag_chain: list[tuple[str, str]] = []
        flag_deps: list[tuple[list[str], str]] = []

        result_var = self._compile_node(
            self.ast, p, var_map, all_outputs, all_flags,
            flag_chain, flag_deps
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

        return p, result_var, {
            "input_names": input_names,
            "result_var": result_var,
            "max_iterations": max_iters,
            "compiled": compiled,
        }

    def _scan_for_division(self, node: Expr):
        if isinstance(node, Num):
            return
        if node.op == '/':
            self._needs_one = True
            self._has_division = True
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
            return dep_depth + 12
        return dep_depth + 1

    def _compile_node(
        self,
        node: Expr,
        p: NumericalProgram,
        var_map: dict,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
        _leaf_idx: list | None = None,
    ) -> str:
        if _leaf_idx is None:
            _leaf_idx = [0]

        if isinstance(node, Num):
            name = self._input_names[_leaf_idx[0]]
            _leaf_idx[0] += 1
            return name

        left_var = self._compile_node(
            node.left, p, var_map, all_outputs, all_flags,
            flag_chain, flag_deps, _leaf_idx,
        )
        right_var = self._compile_node(
            node.right, p, var_map, all_outputs, all_flags,
            flag_chain, flag_deps, _leaf_idx,
        )

        left_flag = f"k_{left_var}" if left_var not in self._input_names else None
        right_flag = f"k_{right_var}" if right_var not in self._input_names else None

        if node.op in ('+', '-'):
            target = self._fresh_var("t")
            flag = f"k_{target}"
            all_outputs.append(target)
            all_flags.append(flag)

            p.linear(left_var, target, 1.0)
            p.linear(right_var, target, -1.0 if node.op == '-' else 1.0)

            dep_flags = [f for f in [left_flag, right_flag] if f is not None]
            if dep_flags:
                flag_deps.append((dep_flags, flag))
            else:
                flag_chain.append(("k_always", flag))
                if "k_always" not in all_flags:
                    all_flags.insert(0, "k_always")

            return target

        if node.op == '*':
            target = self._fresh_var("t")
            flag = f"k_{target}"
            all_outputs.append(target)
            all_flags.append(flag)

            p.product(left_var, right_var, to_output=[(target, 1.0)])

            dep_flags = [f for f in [left_flag, right_flag] if f is not None]
            if dep_flags:
                flag_deps.append((dep_flags, flag))
            else:
                flag_chain.append(("k_always", flag))
                if "k_always" not in all_flags:
                    all_flags.insert(0, "k_always")

            return target

        if node.op == '/':
            return self._compile_division(
                left_var, right_var, left_flag, right_flag,
                p, all_outputs, all_flags, flag_chain, flag_deps,
            )

        raise ValueError(f"Unknown op: {node.op}")

    def _compile_division(
        self,
        a_var: str,
        b_var: str,
        a_flag: str | None,
        b_flag: str | None,
        p: NumericalProgram,
        all_outputs: list[str],
        all_flags: list[str],
        flag_chain: list[tuple[str, str]],
        flag_deps: list[tuple[list[str], str]],
    ) -> str:
        """Emit a Newton-Raphson reciprocal sub-program for a_var / b_var.

        A 16-segment piecewise-linear approximation over [1, 100] seeds x0,
        then three iterations of x_{n+1} = x_n * (2 - b * x_n) refine the
        reciprocal of b_var.  The final quotient quot = a_var * recip is the
        returned output variable.  Each intermediate variable gets its own
        flag so the scheduler activates instructions in strict dependency order.
        """
        i = self._div_counter
        self._div_counter += 1

        seed = f"seed_{i}"
        bx0 = f"bx0_{i}"
        r0 = f"r0_{i}"
        x1 = f"x1_{i}"
        bx1 = f"bx1_{i}"
        r1 = f"r1_{i}"
        x2 = f"x2_{i}"
        bx2 = f"bx2_{i}"
        r2 = f"r2_{i}"
        recip = f"recip_{i}"
        quot = f"quot_{i}"

        nr_vars = [seed, bx0, r0, x1, bx1, r1, x2, bx2, r2, recip, quot]
        nr_flags = [f"k_{v}" for v in nr_vars]

        all_outputs.extend(nr_vars)
        all_flags.extend(nr_flags)

        p.reciprocal_seed(b_var, seed, lo=1.0, hi=100.0, n_segments=16)

        p.product(b_var, seed, to_output=[(bx0, 1.0)])
        p.linear("one", r0, 2.0)
        p.linear(bx0, r0, -1.0)
        p.product(seed, r0, to_output=[(x1, 1.0)])
        p.product(b_var, x1, to_output=[(bx1, 1.0)])
        p.linear("one", r1, 2.0)
        p.linear(bx1, r1, -1.0)
        p.product(x1, r1, to_output=[(x2, 1.0)])
        p.product(b_var, x2, to_output=[(bx2, 1.0)])
        p.linear("one", r2, 2.0)
        p.linear(bx2, r2, -1.0)
        p.product(x2, r2, to_output=[(recip, 1.0)])
        p.product(a_var, recip, to_output=[(quot, 1.0)])

        dep_flags = [f for f in [a_flag, b_flag] if f is not None]

        if dep_flags:
            flag_deps.append((dep_flags, f"k_{seed}"))
        else:
            flag_chain.append(("k_always", f"k_{seed}"))
            if "k_always" not in all_flags:
                all_flags.insert(0, "k_always")

        flag_chain.append((f"k_{seed}", f"k_{bx0}"))
        flag_chain.append((f"k_{bx0}", f"k_{r0}"))
        flag_chain.append((f"k_{r0}", f"k_{x1}"))
        flag_chain.append((f"k_{x1}", f"k_{bx1}"))
        flag_chain.append((f"k_{bx1}", f"k_{r1}"))
        flag_chain.append((f"k_{r1}", f"k_{x2}"))
        flag_chain.append((f"k_{x2}", f"k_{bx2}"))
        flag_chain.append((f"k_{bx2}", f"k_{r2}"))
        flag_chain.append((f"k_{r2}", f"k_{recip}"))
        flag_chain.append((f"k_{recip}", f"k_{quot}"))

        return quot


def compile_and_run(ast: Expr) -> int:
    compiler = ArithmeticExpressionCompiler(ast)
    _, result_var, info = compiler.compile()
    compiled = info["compiled"]

    input_names = info["input_names"]
    leaves = collect_leaves(ast)
    dm = compiled.layout["dim_map"]

    x = np.zeros(compiled.d_model)
    for name, leaf in zip(input_names, leaves):
        x[dm[name]] = float(leaf.value)

    if "one" in dm:
        x[dm["one"]] = 1.0

    if "k_always" in dm:
        x[dm["k_always"]] = 1.0

    state, iters = compiled.forward(x)
    raw = state[dm[result_var]]
    return int(round(raw))


def generate_expression(
    rng: random.Random,
    num_operands: int | None = None,
    ops_allowed: list[str] | None = None,
) -> tuple[Expr, int]:
    """Generate a random arithmetic expression with an integer result in [0, 10^OUT_WIDTH).

    Samples num_operands from a weighted distribution favouring small counts
    when not specified.  Retries up to 1000 times to avoid division-by-zero,
    non-finite results, negative results, overflow, and non-integer quotients.
    Returns the AST and its integer value.
    """
    if num_operands is None:
        weights = [5, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        num_operands = rng.choices(range(2, 21), weights=weights, k=1)[0]

    for _ in range(1000):
        ast = _random_ast(rng, num_operands, ops_allowed)
        try:
            result = evaluate_ast(ast)
        except ZeroDivisionError:
            continue
        if not _is_finite_int(result):
            continue
        int_result = int(round(result))
        if int_result < 0:
            continue
        if int_result >= 10 ** OUT_WIDTH:
            continue
        if abs(result - int_result) > 0.01:
            continue
        return ast, int_result
    raise RuntimeError(f"Failed to generate valid expression with {num_operands} operands")


def _is_finite_int(x: float) -> bool:
    if not np.isfinite(x):
        return False
    return abs(x - round(x)) < 0.01


def _random_ast(rng: random.Random, n: int, ops_allowed: list[str] | None = None) -> Expr:
    if n == 1:
        return Num(rng.randint(0, 99))

    split = rng.randint(1, n - 1)
    left = _random_ast(rng, split, ops_allowed)
    right = _random_ast(rng, n - split, ops_allowed)

    op = rng.choice(ops_allowed if ops_allowed is not None else ['+', '-', '*', '/'])

    if op == '*':
        if isinstance(right, Num):
            right.value = rng.randint(2, 9)
        if isinstance(left, Num):
            left.value = rng.randint(2, 9)
    elif op == '/':
        divisor = rng.randint(2, 9)
        quotient = rng.randint(1, 99)
        dividend = quotient * divisor
        if isinstance(right, Num):
            right.value = divisor
        else:
            right = Num(divisor)
        if isinstance(left, Num):
            left.value = dividend
        else:
            pass
    elif op == '+' or op == '-':
        if isinstance(left, Num):
            left.value = rng.randint(0, 99)
        if isinstance(right, Num):
            right.value = rng.randint(0, 99)

    return BinOp(op, left, right)


def ground_truth(ast: Expr) -> int:
    result = evaluate_ast(ast)
    return int(round(result))
