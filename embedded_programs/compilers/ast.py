"""
Arithmetic expression ASTs.

Provides a tokenizer, a shunting-yard parser that builds an AST of Num/BinOp
nodes, the pure-Python evaluator/ground-truth helpers over that AST, and
generate_expression() for random training-sample generation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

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
    if not math.isfinite(x):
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
