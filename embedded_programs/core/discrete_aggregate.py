"""Count laws over independent item memberships.

:func:`mass_count_dp` is the Poisson-binomial count of how many items are "in";
:func:`mass_count_dp2` is the joint law of two counts over the same items. Both are
multilinear in the per-item masses: each item's masses enter exactly once per term, so
the counts stay certifiable when composed with other degree-one blocks.
"""
from __future__ import annotations

import torch


def _shift(dist: torch.Tensor, dim: int) -> torch.Tensor:
    """Move every count up by one along ``dim``; the top bin falls off (a capped count)."""
    pad = torch.zeros_like(dist.narrow(dim, 0, 1))
    return torch.cat([pad, dist.narrow(dim, 0, dist.shape[dim] - 1)], dim=dim)


def mass_count_dp(in_mass: torch.Tensor, out_mass: torch.Tensor) -> torch.Tensor:
    """Unnormalized Poisson-binomial. ``[..., n]`` per-item masses of "in" and "out" ->
    ``[..., n+1]``, entry ``c`` = sum over item subsets of size ``c`` of the product of their
    in-masses times the other items' out-masses. With ``in + out = 1`` this is the count law;
    unnormalized masses (an item's state already conditioned on other events) keep their
    total, so no mass is renormalized or divided."""
    dist = torch.ones_like(in_mass[..., :1])
    dist = torch.cat([dist, torch.zeros_like(in_mass)], dim=-1)
    for i in range(in_mass.shape[-1]):
        dist = dist * out_mass[..., i: i + 1] + _shift(dist, -1) * in_mass[..., i: i + 1]
    return dist


def mass_count_dp2(m11: torch.Tensor, m10: torch.Tensor, m01: torch.Tensor, m00: torch.Tensor,
                   max_count: int | None = None) -> torch.Tensor:
    """Joint law of two counts over the same items. Each ``[..., n]`` is an item's mass of
    being in (A, B) = (1,1), (1,0), (0,1), (0,0). Returns ``[..., c+1, c+1]`` with
    ``c = max_count or n``; mass of counts above ``c`` is dropped (a unique needs only c=1)."""
    n = m11.shape[-1]
    c = n if max_count is None else max_count
    dist = m11.new_zeros(*m11.shape[:-1], c + 1, c + 1)
    dist[..., 0, 0] = 1.0
    for i in range(n):
        w = [m[..., i, None, None] for m in (m11, m10, m01, m00)]
        up_a = _shift(dist, -2)
        dist = dist * w[3] + up_a * w[1] + _shift(dist, -1) * w[2] + _shift(up_a, -1) * w[0]
    return dist


__all__ = ["mass_count_dp", "mass_count_dp2"]
