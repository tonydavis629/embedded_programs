"""Tensor operations on discrete answer laws with multiple routes to one answer."""
from __future__ import annotations

import torch


def _segments(values):
    # Tuple keys use stable lexicographic sorting, avoiding packed-int overflow.
    keys = values if isinstance(values, tuple) else (values,)
    order = keys[-1].argsort(dim=-1, stable=True)
    for key in reversed(keys[:-1]):
        order = order.gather(-1, key.gather(-1, order).argsort(dim=-1, stable=True))
    sorted_keys = tuple(key.gather(-1, order) for key in keys)
    starts = torch.ones_like(keys[0], dtype=torch.bool)
    starts[..., 1:] = False
    for key in sorted_keys:
        starts[..., 1:] |= key[..., 1:] != key[..., :-1]
    segments = starts.long().cumsum(-1) - 1
    return order, sorted_keys if isinstance(values, tuple) else sorted_keys[0], segments


def merge_answers(values: torch.Tensor, mass: torch.Tensor):
    """Merge equal integer values; unused trailing entries have zero mass.

    Leading dimensions are batch dimensions. Mass is preserved, not renormalized.
    Sorting avoids a quadratic candidate-equality matrix.
    """
    order, sorted_v, segments = _segments(values)
    merged = torch.zeros_like(mass).scatter_add(-1, segments, mass.gather(-1, order))
    unique = torch.zeros_like(values).scatter(-1, segments, sorted_v)
    return unique, merged


def merge_answer_pairs(m: torch.Tensor, e: torch.Tensor, mass: torch.Tensor):
    """Merge canonical mantissa/exponent pairs without quadratic comparisons."""
    order, (sm, se), segments = _segments((m, e))
    merged = torch.zeros_like(mass).scatter_add(-1, segments, mass.gather(-1, order))
    return (torch.zeros_like(m).scatter(-1, segments, sm),
            torch.zeros_like(e).scatter(-1, segments, se), merged)


def brier_loss(values: torch.Tensor, mass: torch.Tensor, gold: torch.Tensor):
    """Per-example multiclass Brier of a normalized answer law, using only its label."""
    _, merged = merge_answers(values, mass)
    target_mass = (mass * (values == gold.unsqueeze(-1))).sum(-1)
    return merged.square().sum(-1) - 2 * target_mass + 1


def collision_inner(v0, m0, v1, m1):
    """Inner product of two answer laws, including all aliases in each law."""
    values = torch.cat([v0, v1], -1)
    order, _, segments = _segments(values)
    p = torch.cat([m0, torch.zeros_like(m1)], -1)
    q = torch.cat([torch.zeros_like(m0), m1], -1)
    p = torch.zeros_like(p).scatter_add(-1, segments, p.gather(-1, order))
    q = torch.zeros_like(q).scatter_add(-1, segments, q.gather(-1, order))
    return (p * q).sum(-1)


def paired_brier(values, mass, logp, gold, *, baseline="fixed"):
    """Unbiased value and gradient from independent pairs of conditional answer laws.

    The gradient has both the conditional path derivative and the score of the
    sampled prefix. Dropping either term is biased. The constant 1 is removed
    from the score term as a fixed baseline. The zero-valued correction keeps
    the displayed loss equal to the sampled proper score.
    """
    v0, v1 = values[:, 0::2], values[:, 1::2]
    m0, m1 = mass[:, 0::2], mass[:, 1::2]
    py0 = (m0 * (v0 == gold[:, None, None])).sum(-1)
    py1 = (m1 * (v1 == gold[:, None, None])).sum(-1)
    h = collision_inner(v0, m0, v1, m1) - py0 - py1
    scores = logp[:, 0::2] + logp[:, 1::2]
    credit = h.detach()
    if baseline == "loo":
        # Other independent pairs form a valid question-specific baseline. Using
        # this pair in its own baseline would shrink its expected score gradient.
        credit = credit - (credit.sum(-1, keepdim=True) - credit) / (credit.shape[-1] - 1)
    correction = credit * scores
    loss = (h + 1).mean()
    return loss + (correction - correction.detach()).mean(), loss.detach()
