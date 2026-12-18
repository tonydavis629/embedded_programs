"""Compiled arithmetic package.

The one :class:`ArithmeticSolver` (a differentiable soft slot-DAG executor with an exact
:meth:`~ArithmeticSolver.solve_program` corner) lives in :mod:`arithmetic_solver`, built
on the shared ``(m, e)`` kernels in :mod:`arith_kernels`; the in-graph number reader is
:mod:`number_extractor`.
"""

from embedded_programs.gsm8k.program.arithmetic_solver import (
    STATUS_DIVIDE_BY_ZERO,
    STATUS_EXPONENT_OVERFLOW,
    STATUS_INVALID_PROGRAM,
    STATUS_OK,
    ArithmeticSolveResult,
    ArithmeticSolver,
    canonicalize,
    gold_mass_logprob,
)

__all__ = [
    "ArithmeticSolver",
    "ArithmeticSolveResult",
    "STATUS_DIVIDE_BY_ZERO",
    "STATUS_EXPONENT_OVERFLOW",
    "STATUS_INVALID_PROGRAM",
    "STATUS_OK",
    "canonicalize",
    "gold_mass_logprob",
]
