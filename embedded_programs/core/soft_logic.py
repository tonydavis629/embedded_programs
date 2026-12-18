"""Shared multilinear-extension (MLE) primitive library — single source of truth.

Every discrete op ``f: {0,1}^n -> R`` has a *unique multilinear extension*: the polynomial
that agrees EXACTLY with ``f`` on the simplex vertices (Boolean / one-hot inputs -> hard,
exact) and equals the product-measure expectation in the interior (dense inputs -> soft /
marginalized). That single object IS the soft-vs-hard knob: feed it one-hot distributions and
it computes the exact discrete result; feed it dense distributions and it marginalizes. The
only knob is input sparsity — no temperature, no mode flag, no branch. (A temperature softmax
is the *wrong* primitive: ``max -> softmax`` is exact only as ``tau -> 0``.)

Each function below is the MLE of one discrete op and is vertex-exact by construction. Because
every primitive is a polynomial in its inputs, the library is branch-free and trivially
ONNX-exportable.

Consumers (so both domains share one executor):
* arithmetic (``...arithmetic.arithmetic_solver``) — ``p_and`` (operand / op mass products),
  ``p_not`` + ``p_where`` (soft overwrite gate, answer pointer). Its one-hot corner is the
  exact hard RPN evaluator ``solve_program``.
* SAT (``...dpll.soft_eval``) — ``p_any`` / ``p_all`` / ``p_and`` / ``p_not`` / ``exactly_one`` /
  ``p_select`` for soft clause evaluation. Its one-hot corner is the exact hard DPLL
  ``_clause_state``.
* coreference (``...qwen_sat_parallel.soft_coref``) — ``p_eq`` (soft key equality).

Vertex-exactness (``soft_op(boolean) == hard_op(boolean)``) is the contract the whole design
rests on; it is asserted primitive-by-primitive in ``tests/core/test_soft_logic.py``.
"""
from __future__ import annotations

import torch


def p_not(a: torch.Tensor) -> torch.Tensor:
    """MLE of ``~a``: ``1 - a``."""
    return 1.0 - a


def p_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MLE of ``a & b``: ``a * b`` (product t-norm; broadcasts)."""
    return a * b


def p_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MLE of ``a | b``: ``a + b - a*b`` (inclusion-exclusion; broadcasts)."""
    return a + b - a * b


def p_all(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of ``x.all(dim)``: ``prod(x, dim)`` (soft AND over ``dim``)."""
    return x.prod(dim=dim)


def p_any(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of ``x.any(dim)``: ``1 - prod(1-x, dim)`` (soft OR over ``dim``)."""
    return 1.0 - (1.0 - x).prod(dim=dim)


def p_select(p: torch.Tensor, v: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of ``gather(v, argmax(p))``: ``sum(p*v, dim)`` — the expectation of ``v`` under ``p``.

    One-hot ``p`` picks ``v`` at the hot index (exact); dense ``p`` returns the mixture mean."""
    return (p * v).sum(dim=dim)


def p_eq(p: torch.Tensor, q: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of ``argmax(p) == argmax(q)``: ``sum(p*q, dim)`` — soft key equality.

    One-hot ``p,q`` -> 1 iff they share the hot index (exact); dense -> the collision
    probability of the two distributions. The all-pairs Gram ``q @ q^T`` used by soft
    coreference is exactly this inner product applied pairwise."""
    return (p * q).sum(dim=dim)


def p_where(g: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MLE of ``where(g_bool, a, b)``: ``g*a + (1-g)*b`` (soft gate; broadcasts)."""
    return g * a + (1.0 - g) * b


def _exclusive_cumprod(c: torch.Tensor, dim: int) -> torch.Tensor:
    """Exclusive prefix product ``out[i] = prod_{j<i} c[j]`` with ``out[0]=1`` (branch-free)."""
    n = c.shape[dim]
    incl = torch.cumprod(c, dim=dim)
    pad = torch.ones_like(c.narrow(dim, 0, 1))
    return torch.cat([pad, incl.narrow(dim, 0, n - 1)], dim=dim)


def pick_one(sel: torch.Tensor, rest: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of "one index fires ``sel`` and every other index satisfies ``rest``":
    ``sum_i sel_i * prod_{j != i} rest_j``.

    Computed from complementary prefix/suffix products of ``rest`` (a stable recurrence)
    rather than a literal leave-one-out, so it never divides the total product by ``rest_i``
    (which can be 0). ``exactly_one`` is the ``rest = 1 - sel`` corner; unit-clause detection
    in :mod:`...dpll.soft_eval` is the ``sel = unassigned, rest = falsified`` instance."""
    prefix = _exclusive_cumprod(rest, dim)                                          # prod_{j<i}
    suffix = torch.flip(_exclusive_cumprod(torch.flip(rest, [dim]), dim), [dim])    # prod_{j>i}
    return (sel * prefix * suffix).sum(dim=dim)


def exactly_one(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """MLE of ``x.sum(dim) == 1``: ``sum_i x_i * prod_{j != i}(1 - x_j)``."""
    return pick_one(x, 1.0 - x, dim)


__all__ = ["p_not", "p_and", "p_or", "p_all", "p_any", "p_select", "p_eq", "p_where",
           "pick_one", "exactly_one"]
