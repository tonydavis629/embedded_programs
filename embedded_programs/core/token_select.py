"""Pick tokens out of a padded sequence by a boolean mask (image tokens, question tokens)."""
from __future__ import annotations

import torch


def gather_masked_tokens(hidden: torch.Tensor, select: torch.Tensor, n_max: int
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """``hidden [B, T, H]``, ``select [B, T]`` bool -> ``(tokens [B, n_max, H], mask [B, n_max])``.

    Selected tokens keep their order and are packed to the front; rows with fewer than
    ``n_max`` are zero-padded, rows with more are truncated. Selecting by id rather than by
    position is independent of padding side. Differentiable in ``hidden``."""
    B, _, H = hidden.shape
    rank = select.long().cumsum(1) - 1
    keep = select & (rank < n_max)
    b, t = keep.nonzero(as_tuple=True)
    tokens = hidden.new_zeros(B, n_max, H)
    tokens[b, rank[b, t]] = hidden[b, t]
    mask = hidden.new_zeros(B, n_max)
    mask[b, rank[b, t]] = 1
    return tokens, mask


__all__ = ["gather_masked_tokens"]
