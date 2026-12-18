"""Arithmetic operator codes — canonical leaf at the compiler layer.

This is the single source of truth for op-codes. The compiler layer can pull
these constants without triggering the ``data`` package init, and the data layer re-exports them from
``data.arithmetic._ops`` for its historical import paths.
"""
from __future__ import annotations

OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_DIV = 3
OP_NOP = -1

OP_CHARS = {"+": "+", "-": "-", "*": "*", "/": "/"}

__all__ = ["OP_ADD", "OP_SUB", "OP_MUL", "OP_DIV", "OP_NOP", "OP_CHARS"]
