"""Distribution-native coreference-consistency training signal for the parallel SAT reader.

The deployed scored path (``extractor.clauses_to_cnf``) resolves coreference by HARD equality
of argmax coordinate keys, so two occurrences of the same variable whose argmax coords disagree
split into different variables — the large-problem ("binding decay") failure. This module trains
the reader to make coreference correct AT THE DISTRIBUTION LEVEL: a literal's key distribution over
the ``C0 x C1 x C2`` product space is the outer product of its three axis softmaxes, so the soft
coreference between literals ``i`` and ``j`` is

    A[i,j] = <q_i, q_j> = <qc0_i,qc0_j> * <qc1_i,qc1_j> * <qc2_i,qc2_j>

— the *expected* key match (the differentiable relaxation of ``key_i == key_j``), factorized into
three small Gram matmuls (the 90-dim product space is never materialized). :func:`coref_consistency_loss`
pulls this soft overlap toward the GOLD variable partition, coupling occurrences that per-axis coord
CE leaves independent. This is what lifts the single-pass solver to its IID best while the scored
verdict path stays the exact compiled argmax DPLL (the loss only shapes the head's distributions).
"""
from __future__ import annotations

import torch

from embedded_programs.core.soft_logic import p_eq


def keys_eq(keys: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Hard key-equality equivalence ``eq`` [B,A,A] from integer atom keys ``keys`` [B,A].

    Used as the GOLD coreference target (two literals are coreferent iff they share a gold key)."""
    k = torch.where(present, keys, torch.full_like(keys, -1))
    return (k.unsqueeze(2) == k.unsqueeze(1)) & present.unsqueeze(2) & present.unsqueeze(1)


def soft_coref_sim(qc0: torch.Tensor, qc1: torch.Tensor, qc2: torch.Tensor) -> torch.Tensor:
    """Factorized soft coreference ``A[i,j] = <q_i,q_j>`` over the product key space.

    ``qc*`` are ``[B,A,Cx]`` per-axis probability distributions. Because the per-literal key
    distribution is the product ``qc0 (x) qc1 (x) qc2``, its inner product factorizes into the
    three axis Gram matrices, so the 90-dim joint key space is never built. Each axis Gram entry
    ``A[i,j] = sum_c q_i[c] q_j[c]`` is exactly the soft key-equality :func:`soft_logic.p_eq`
    (the MLE of ``argmax(q_i)==argmax(q_j)``) applied over every literal pair. Returns ``[B,A,A]``
    in ``[0,1]`` (symmetric; diagonal = ``sum q^2`` = key sharpness)."""
    # All-pairs p_eq per axis (broadcast i over dim 2, j over dim 1); only the small per-axis
    # C (<=6) is materialized, never the 90-dim joint. Product over axes = joint key equality.
    return (p_eq(qc0.unsqueeze(2), qc0.unsqueeze(1))
            * p_eq(qc1.unsqueeze(2), qc1.unsqueeze(1))
            * p_eq(qc2.unsqueeze(2), qc2.unsqueeze(1)))


def coref_consistency_loss(qc0, qc1, qc2, gold_key, present, *,
                           pos_weight_cap: float = 50.0, eps: float = 1e-6) -> torch.Tensor:
    """Pull the soft coreference ``<q_i,q_j>`` toward the GOLD variable partition.

    Per-axis coord CE supervises each literal independently, so coreferent occurrences can drift
    apart and split under argmax. This couples them — BCE on the soft similarity with target 1 for
    gold-coreferent literal pairs (same gold key) and 0 otherwise, over off-diagonal present pairs.

    ``qc*`` ``[B,A,Cx]`` are the head's per-axis softmaxes; ``gold_key`` ``[B,A]`` is the gold atom
    key per slot; ``present`` ``[B,A]`` gates gold-active slots. ``B`` indexes INDEPENDENT problems
    (coreference never crosses problems), ``A = conditions * K_slots``. Coreferent pairs are rare, so
    positives are upweighted by ``neg/pos`` (capped). Gold is a training target only, never at eval.
    """
    B, A = present.shape
    sim = soft_coref_sim(qc0, qc1, qc2).clamp(eps, 1 - eps)            # [B,A,A]
    target = keys_eq(gold_key, present).float()                       # [B,A,A] gold coreference
    eye = torch.eye(A, dtype=torch.bool, device=present.device).unsqueeze(0)
    pair = (present.unsqueeze(2) & present.unsqueeze(1) & ~eye).float()  # off-diagonal, both present
    pos = (target * pair).sum().clamp_min(1.0)
    neg = ((1.0 - target) * pair).sum().clamp_min(1.0)
    pos_w = (neg / pos).clamp(max=pos_weight_cap)
    bce = -(pos_w * target * sim.log() + (1.0 - target) * (1.0 - sim).log())
    return (bce * pair).sum() / pair.sum().clamp_min(1.0)


def joint_coref_consistency_loss(qkey, gold_key, present, *, pos_weight_cap: float = 50.0, eps: float = 1e-6):
    """Coreference-consistency loss for the JOINT key head.

    Same target as :func:`coref_consistency_loss` (pull ``<q_i,q_j>`` toward the gold variable
    partition) but ``qkey`` ``[B,A,nkey]`` is a single softmax over the whole key space, so the soft
    coreference is one Gram matrix ``qkey @ qkey^T`` (no factorization). ``gold_key`` ``[B,A]`` integer
    atom key, ``present`` ``[B,A]`` gates gold-active slots."""
    B, A = present.shape
    sim = (qkey @ qkey.transpose(1, 2)).clamp(eps, 1 - eps)            # [B,A,A]
    target = keys_eq(gold_key, present).float()
    eye = torch.eye(A, dtype=torch.bool, device=present.device).unsqueeze(0)
    pair = (present.unsqueeze(2) & present.unsqueeze(1) & ~eye).float()
    pos = (target * pair).sum().clamp_min(1.0)
    neg = ((1.0 - target) * pair).sum().clamp_min(1.0)
    pos_w = (neg / pos).clamp(max=pos_weight_cap)
    bce = -(pos_w * target * sim.log() + (1.0 - target) * (1.0 - sim).log())
    return (bce * pair).sum() / pair.sum().clamp_min(1.0)


__all__ = ["keys_eq", "soft_coref_sim", "coref_consistency_loss", "joint_coref_consistency_loss"]
