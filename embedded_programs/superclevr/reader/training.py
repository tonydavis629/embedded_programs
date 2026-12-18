"""Shared training pieces for the Super-CLEVR scripts: the answer objective on the candidate
mixture, weight annealing, batching with an optional warm phase, and the cosine schedule."""
from __future__ import annotations

import math
import random

import torch

from embedded_programs.superclevr.reader.objectives import exact_nll
from embedded_programs.superclevr.reader.reader import mixture_law


def answer_objective(inventory, scene, program, gold, *, k, cover, cover_min, explore=0, entropy_weight=0.0,
                     legal_conditioned=0.0, rows=None, part_space=None, nll_floor=0.0, sample=0):
    """``-log P(gold and legal)`` on the candidate mixture, plus what to log. ``rows`` / ``part_space``
    execute on a per-image scene with part laws (the part reader's scene); ``nll_floor`` bounds the
    gradient of rows the belief cannot explain.

    Exploration: ``explore`` random skeletons (shared by the batch) join the candidates, and
    ``entropy_weight`` rewards a spread skeleton law. Both only keep every skeleton in play while
    the scene belief is still uninformative: early on, the shortest skeletons (fewest ``unique``
    nodes, least illegal mass) explain answers best whatever the question, and the skeleton law
    otherwise collapses onto them within tens of steps (first smoke run).

    ``legal_conditioned`` = lambda adds ``lambda * log P(legal)``: at 1 the loss is
    ``-log P(gold | every unique legal)``, the question's presupposition that its referents exist
    and are unique. The joint loss (lambda = 0) also rewards scenes with almost no objects, since
    with uninformative attributes most ``unique`` calls over many present slots are illegal."""
    n = inventory.used.shape[0]
    ids = torch.randperm(n)[:explore] if explore else None
    mix = mixture_law(inventory, scene, program, k=k, cover=cover, cover_min=cover_min, explore=ids, rows=rows,
                      part_space=part_space, sample=sample)
    entropy = -(program.skel_logp.exp() * program.skel_logp).sum(-1).mean()
    loss = exact_nll(mix.mass, gold, nll_floor) - entropy_weight * entropy
    if legal_conditioned:
        loss = loss + legal_conditioned * mix.mass.sum(-1).clamp_min(1e-30).log().mean()
    return loss, {"loss": loss.item(), "answer_nll": exact_nll(mix.mass, gold).item(), "skeleton_entropy": entropy.item(),
                  "captured": mix.captured.mean().item(), "invalid": mix.invalid.mean().item(),
                  "candidates": (mix.weight > 0).sum(1).float().mean().item()}


def annealed(weight: float, step: int, total: int, fraction: float) -> float:
    """``weight`` decaying linearly to 0 over the first ``fraction`` of training."""
    return weight * max(0.0, 1 - step / max(1, fraction * total)) if fraction else weight


def batches(rows: list[dict], *, batch: int, epochs: int, seed: int, curriculum_templates=(),
            curriculum_steps: int = 0) -> list[tuple[int, list[dict]]]:
    """``(epoch, rows)`` for every training step. An optional warm phase (epoch -1) first draws
    ``curriculum_steps`` batches from ``curriculum_templates`` only; the template is question
    metadata used to order data, never a loss target."""
    out = []
    pool = [r for r in rows if r["template"] in set(curriculum_templates)]
    rng = random.Random(seed)
    while len(out) < curriculum_steps:
        rng.shuffle(pool)
        out += [(-1, pool[s:s + batch]) for s in range(0, len(pool) - batch + 1, batch)]
    out = out[:curriculum_steps]
    for epoch in range(epochs):
        order = list(range(len(rows)))
        random.Random(seed + epoch).shuffle(order)
        out += [(epoch, [rows[i] for i in order[s:s + batch]]) for s in range(0, len(order), batch)]
    return out


def cosine_schedule(optimizer, total_steps: int, warmup_fraction: float):
    warmup = max(1, int(total_steps * warmup_fraction))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total_steps - warmup))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


__all__ = ["annealed", "answer_objective", "batches", "cosine_schedule"]
