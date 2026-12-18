"""A plain calculator tool: one arithmetic expression, run on the compiled arithmetic solver.

The expression is read into literal leaves and a post-order list of steps; the steps run
through `ArithmeticSolver.solve_program`, the same exact add/sub/mul/div kernels that
the other GSM8K arms use. Only numbers, + - * /, unary minus and parentheses are accepted.
"""
from __future__ import annotations

import ast
from decimal import Decimal

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver, STATUS_OK, canonicalize
from embedded_programs.gsm8k.arguments import OPERATIONS

_BINARY = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div'}


def compile_expression(expression, *, max_leaves, max_ops):
    """(leaves, steps) with steps (op, left, right) over leaf and earlier-step slots, or None."""
    leaves, steps, seen = [], [], {}

    def leaf(value):
        leaves.append(value)
        return len(leaves) - 1

    def walk(node):
        # A repeated subexpression is computed once, so expanded reference programs stay within the bounds.
        key = ast.dump(node)
        if key not in seen:
            seen[key] = visit(node)
        return seen[key]

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return leaf(Decimal(str(node.value)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
                return leaf(-Decimal(str(node.operand.value)))
            zero = leaf(Decimal(0))
            steps.append(('sub', zero, walk(node.operand)))
            return ('step', len(steps) - 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            steps.append((_BINARY[type(node.op)], left, right))
            return ('step', len(steps) - 1)
        raise ValueError('unsupported expression')

    try:
        walk(ast.parse(expression, mode='eval').body)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not 0 < len(leaves) <= max_leaves or len(steps) > max_ops:
        return None
    # Step t writes slot len(leaves) + t; resolve step references to those slots.
    slot = lambda ref: len(leaves) + ref[1] if isinstance(ref, tuple) else ref
    return leaves, [(op, slot(a), slot(b)) for op, a, b in steps]


class Calculator:
    def __init__(self, *, device, max_leaves=32, max_ops=32):
        self.device, self.max_leaves, self.max_ops = device, max_leaves, max_ops
        self.solver = ArithmeticSolver(max_leaves + max_ops, max_ops, top_k=1).to(device)

    @torch.no_grad()
    def evaluate_many(self, expressions):
        """Exact values as Decimal; an unreadable expression, overflow or division by zero is None."""
        compiled = [compile_expression(x, max_leaves=self.max_leaves, max_ops=self.max_ops)
                    if isinstance(x, str) else None for x in expressions]
        m = torch.zeros(len(compiled), self.max_leaves, dtype=torch.long)
        e = torch.zeros_like(m)
        n = torch.ones(len(compiled), dtype=torch.long)
        ops = torch.zeros(len(compiled), self.max_ops, 4, dtype=torch.long)
        ops[:, :, 0] = -1
        for b, item in enumerate(compiled):
            if item is None:
                continue
            leaves, steps = item
            for j, value in enumerate(leaves):
                sign, digits, exponent = value.as_tuple()
                m[b, j] = (-1) ** sign * int(''.join(map(str, digits)))
                e[b, j] = exponent
            n[b] = len(leaves)
            for t, (op, left, right) in enumerate(steps):
                ops[b, t] = torch.tensor([OPERATIONS.index(op), left, right, len(leaves) + t])
        m, e = canonicalize(m, e)
        m, e, status = [x.tolist() for x in self.solver.solve_program(
            m.to(self.device), e.to(self.device), ops.to(self.device), n.to(self.device))]
        return [Decimal(m[i]).scaleb(e[i]) if item is not None and status[i] == STATUS_OK else None
                for i, item in enumerate(compiled)]
