"""Vertex-exactness contract for the shared MLE primitive library.

The whole soft/hard unification rests on one property: each primitive is the *multilinear
extension* of a discrete op, so it must agree EXACTLY with that hard op on the simplex
vertices (Boolean / one-hot inputs). These tests draw random Boolean/one-hot tensors and
assert ``soft_op(boolean) == hard_op(boolean)`` bit-for-bit. A handful of interior checks
confirm the soft (dense) behavior is the product-measure expectation, not a temperature
relaxation.
"""
from __future__ import annotations

import torch

from embedded_programs.core.soft_logic import (
    exactly_one,
    p_all,
    p_and,
    p_any,
    p_eq,
    p_not,
    p_or,
    p_select,
    p_where,
)

torch.manual_seed(20260618)


def _bool(*shape) -> torch.Tensor:
    """Random {0,1} float tensor (a simplex-vertex Boolean)."""
    return (torch.rand(*shape) > 0.5).float()


def _onehot(shape, dim: int = -1) -> torch.Tensor:
    """Random one-hot float tensor along ``dim`` (a categorical-simplex vertex)."""
    x = torch.rand(*shape)
    idx = x.argmax(dim=dim, keepdim=True)
    return torch.zeros_like(x).scatter_(dim, idx, 1.0)


def _exact(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape, (a.shape, b.shape)
    assert torch.equal(a, b.to(a.dtype)), (a, b)


# --------------------------------------------------------------- elementwise Boolean ops
def test_p_not_vertex_exact() -> None:
    for shape in [(64,), (8, 16), (4, 5, 6)]:
        a = _bool(*shape)
        _exact(p_not(a), (~a.bool()).float())


def test_p_and_vertex_exact() -> None:
    for shape in [(64,), (8, 16), (4, 5, 6)]:
        a, b = _bool(*shape), _bool(*shape)
        _exact(p_and(a, b), (a.bool() & b.bool()).float())


def test_p_or_vertex_exact() -> None:
    for shape in [(64,), (8, 16), (4, 5, 6)]:
        a, b = _bool(*shape), _bool(*shape)
        _exact(p_or(a, b), (a.bool() | b.bool()).float())


def test_p_where_vertex_exact() -> None:
    for shape in [(64,), (8, 16), (4, 5, 6)]:
        g = _bool(*shape)
        a, b = torch.randn(*shape), torch.randn(*shape)
        _exact(p_where(g, a, b), torch.where(g.bool(), a, b))


# ------------------------------------------------------------------- reductions over a dim
def test_p_all_vertex_exact() -> None:
    for shape, dim in [((8, 16), -1), ((4, 5, 6), 1), ((4, 5, 6), 2)]:
        x = _bool(*shape)
        _exact(p_all(x, dim), x.bool().all(dim=dim).float())


def test_p_any_vertex_exact() -> None:
    for shape, dim in [((8, 16), -1), ((4, 5, 6), 1), ((4, 5, 6), 2)]:
        x = _bool(*shape)
        _exact(p_any(x, dim), x.bool().any(dim=dim).float())


def test_exactly_one_vertex_exact() -> None:
    for shape, dim in [((8, 1), -1), ((8, 16), -1), ((4, 5, 6), 1), ((4, 5, 6), 2)]:
        x = _bool(*shape)
        _exact(exactly_one(x, dim), (x.bool().sum(dim=dim) == 1).float())


# ----------------------------------------------------------- selection / equality over a dim
def test_p_select_vertex_exact() -> None:
    for shape, dim in [((8, 16), -1), ((4, 5, 6), 1), ((4, 5, 6), 2)]:
        p = _onehot(shape, dim)
        v = torch.randn(*shape)
        hard = v.gather(dim, p.argmax(dim=dim, keepdim=True)).squeeze(dim)
        _exact(p_select(p, v, dim), hard)


def test_p_eq_vertex_exact() -> None:
    for shape, dim in [((8, 16), -1), ((4, 5, 6), 1), ((4, 5, 6), 2)]:
        p, q = _onehot(shape, dim), _onehot(shape, dim)
        _exact(p_eq(p, q, dim), (p.argmax(dim=dim) == q.argmax(dim=dim)).float())


# ------------------------------------------------------------ interior (soft) sanity checks
def test_interior_is_product_measure_expectation() -> None:
    # dense inputs -> product-measure expectation, NOT a softmax relaxation.
    a = torch.tensor([0.3, 0.7, 0.5])
    b = torch.tensor([0.6, 0.2, 0.9])
    torch.testing.assert_close(p_and(a, b), a * b)
    torch.testing.assert_close(p_or(a, b), a + b - a * b)
    # p_any over a dim equals 1 - prod(1-x): independent-OR probability.
    x = torch.tensor([0.1, 0.2, 0.5])
    torch.testing.assert_close(p_any(x, -1), 1.0 - (1.0 - x).prod())


def test_exactly_one_interior_matches_analytic() -> None:
    # P(exactly one success) for independent Bernoulli(p_i).
    p = torch.tensor([0.2, 0.5, 0.7])
    analytic = (
        p[0] * (1 - p[1]) * (1 - p[2])
        + (1 - p[0]) * p[1] * (1 - p[2])
        + (1 - p[0]) * (1 - p[1]) * p[2]
    )
    torch.testing.assert_close(exactly_one(p, -1), analytic)


def test_p_where_is_convex_combination() -> None:
    g = torch.tensor([0.25, 0.75])
    a, b = torch.tensor([10.0, 20.0]), torch.tensor([0.0, 0.0])
    torch.testing.assert_close(p_where(g, a, b), g * a)
