"""Training objectives for the Super-CLEVR readers.

``exact_nll`` is the answer-only loss of the part reader. ``program_supervision_loss`` uses gold
programs and trains the declared supervised program head; nothing here feeds a metric.
"""
from __future__ import annotations

import torch
from torch import Tensor


def exact_nll(mass: Tensor, gold: Tensor, floor: float = 0.0) -> Tensor:
    """``-log (P(gold and every unique legal) + floor)`` on the candidate mixture, averaged. Rows the
    belief cannot explain (a missed object) have P = 0 and would otherwise clip the whole batch
    gradient through their 1/P; ``floor`` bounds it."""
    return -(mass.gather(1, gold[:, None]).squeeze(1) + floor).clamp_min(1e-30).log().mean()


def shared_program_nll(logp: Tensor, likelihood: Tensor, floor: float = 0.0) -> Tensor:
    """Training loss for one program explaining several scenes of the same question.

    ``logp [B,P]`` is the question-only program law; ``likelihood [B,V,P]``
    contains each program's likelihood of each training answer. Marginalize after
    multiplying the V observations, then scale to a per-observation loss. Sharing
    parameters across independent answer marginals would be a different objective.
    """
    evidence = (likelihood + floor).clamp_min(1e-30).log().sum(1)
    return -(logp + evidence).logsumexp(-1).mean() / likelihood.shape[1]


def program_supervision_loss(skel_logp: Tensor, slot_logp: Tensor, gold_skeleton: Tensor,
                             gold_slots: Tensor, used: Tensor) -> Tensor:
    """Supervised program head: CE on the gold skeleton and on the slots that skeleton uses."""
    if slot_logp.dim() == 4:                                                             # per-skeleton laws
        slot_logp = slot_logp[torch.arange(len(gold_skeleton), device=slot_logp.device), gold_skeleton]
    mask = used.to(slot_logp.device)[gold_skeleton].float()                             # [B, S]
    slot_nll = -slot_logp.gather(2, gold_slots[..., None]).squeeze(-1)
    return (-skel_logp.gather(1, gold_skeleton[:, None]).mean()
            + (slot_nll * mask).sum() / mask.sum().clamp_min(1))


__all__ = ["exact_nll", "shared_program_nll", "program_supervision_loss"]
