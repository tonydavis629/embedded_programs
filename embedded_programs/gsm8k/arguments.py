"""Compile supplied training calculator expressions into bounded argument supervision."""
from __future__ import annotations

import ast
from fractions import Fraction
import json
import operator

from embedded_programs.gsm8k.reader.constant_bank import DEFAULT_CONSTANTS

OPERATIONS = ("add", "sub", "mul", "div")
CONSTANTS = DEFAULT_CONSTANTS
_BINARY = {ast.Add: ("add", operator.add), ast.Sub: ("sub", operator.sub),
           ast.Mult: ("mul", operator.mul), ast.Div: ("div", operator.truediv)}


def argument_target(leaves: list[Fraction], steps: list[str], answer, *, max_ops=10) -> dict:
    """Compile the reference arithmetic, never search for an answer-producing program.

    Calculator annotations identify values, not text spans. Equal-valued operands use
    the latest computed result, else the first visible occurrence, else the fixed bank.
    This is canonical numeric binding supervision, not a claim of annotated semantic
    span identity. Ambiguities are counted. No number absent from these sources can be
    introduced, including a final answer mentioned only on an annotation's right side.
    """
    if not steps:
        return {"reason": "no_checkable_step"}
    fixed = {}
    for i, value in enumerate([*leaves, *map(Fraction, CONSTANTS)]):
        fixed.setdefault(value, []).append(i)
    scratch, program = {}, []
    ambiguous = 0

    def compile_node(node):
        nonlocal ambiguous
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            value = -Fraction(str(node.operand.value))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, a = compile_node(node.left)
            right, b = compile_node(node.right)
            op, apply = _BINARY[type(node.op)]
            value = apply(a, b)
            if len(program) >= max_ops:
                raise ValueError("too_deep")
            target = len(leaves) + len(CONSTANTS) + len(program)
            program.append([op, left, right])
            scratch[value] = target
            return target, value
        else:
            raise ValueError("unsupported_calculator_syntax")
        choices = ([scratch[value]] if value in scratch else []) + fixed.get(value, [])
        if not choices:
            raise ValueError("unresolved")
        ambiguous += int(len(choices) > 1)
        return choices[0], value

    try:
        value = None
        for step in steps:
            expression, result = step.rsplit("=", 1)
            expression = expression.replace(",", "").replace("×", "*").replace("x", "*")
            _, value = compile_node(ast.parse(expression.strip(), mode="eval").body)
            if value != Fraction(result.replace(",", "").strip()):
                return {"reason": "incorrect_calculator_step"}
        if not program:
            return {"reason": "no_checkable_step"}
        if scratch.get(value) != len(leaves) + len(CONSTANTS) + len(program) - 1:
            return {"reason": "nonterminal_reference"}
        if value != Fraction(str(answer)):
            return {"reason": "not_answer"}
    except (SyntaxError, TypeError, ZeroDivisionError):
        return {"reason": "unsupported_calculator_syntax"}
    except ValueError as error:
        reason = str(error)
        return {"reason": reason if reason in {"unresolved", "too_deep", "unsupported_calculator_syntax"}
                else "unsupported_calculator_syntax"}
    return {"program": program, "tool_target": "program = " + json.dumps(program), "reason": None,
            "source": "training calculator expressions; canonical exact-value operand bindings",
            "ambiguous_bindings": ambiguous, "num_text_operands": len(leaves)}
