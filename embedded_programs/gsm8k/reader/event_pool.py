"""Pool per-number ("event") representations from the LLM hidden states.

Numbers are typed in the question, and the data pipeline already records each
operand's digit/sign token positions in fixed ``ARITH_SCI_DIGITS_PER_GROUP`` blocks
ordered by text appearance (``input_positions``). Mean-pooling the hidden states
over a number's positions yields one rep per number in **text order** — exactly the
leaf-slot order the soft executor expects.
"""
from __future__ import annotations

import torch

from embedded_programs.compilers.arithmetic import ARITH_SCI_DIGITS_PER_GROUP


def pool_event_reps(
    hidden: torch.Tensor,
    input_positions: torch.Tensor,
    *,
    n_groups: int,
    group_width: int = ARITH_SCI_DIGITS_PER_GROUP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool ``hidden[B,T,H]`` over each number span -> ``reps[B,n_groups,H]``.

    ``input_positions[B, n_groups*group_width]`` holds token positions (``-1`` pad).
    Returns ``(reps, present)`` where ``present[B,n_groups]`` flags groups with at
    least one valid token.
    """
    B, T, H = hidden.shape
    w = int(group_width)
    pos = input_positions[:, : n_groups * w].reshape(B, n_groups, w)   # [B,G,w]
    valid = pos >= 0
    safe = pos.clamp(min=0, max=T - 1)
    flat = safe.reshape(B, n_groups * w)
    gathered = torch.gather(
        hidden, 1, flat.unsqueeze(-1).expand(B, n_groups * w, H)
    ).reshape(B, n_groups, w, H)
    mask = valid.unsqueeze(-1).to(hidden.dtype)
    summed = (gathered * mask).sum(dim=2)                              # [B,G,H]
    count = mask.sum(dim=2).clamp_min(1.0)
    reps = summed / count
    present = valid.any(dim=2)
    return reps, present


__all__ = ["pool_event_reps"]
