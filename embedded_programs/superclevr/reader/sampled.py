"""Adapter GRPO for Super-CLEVR: the SPACE reader's beliefs trained by sampled rewards.

The beliefs are the ones SPACE executes exactly (``reader.mixture_law``): a skeleton law, slot
laws (per skeleton for the lexical adapter, with its arity and postfix priors already inside),
and the scene belief, whose part laws come from the learned part reader. Here a *complete*
argument set is drawn from them instead: a skeleton, its slot values, every object slot's state
(absent or one attribute combo), every relation bit and every part state. Each draw is a one-hot
scene, so the exact belief executor returns a one-hot answer law: it is the discrete executor.
Only the learning signal differs from SPACE.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from embedded_programs.superclevr.program.belief_executor import execute_programs
from embedded_programs.superclevr.program.program_inventory import assignment_logp, candidate_laws
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief
from embedded_programs.core.policy_gradient import predictable_advantages
from embedded_programs.superclevr.reader.reader import ProgramBelief


class Draw(NamedTuple):
    skel: Tensor            # [B, G]
    slots: Tensor           # [B, G, N_SLOTS]; unused slots 0
    scene: SceneBelief      # one-hot, rows [B * G]
    logp: Tensor            # [B, G] log-probability of the whole draw (differentiable)


def _categorical(probs: Tensor, G: int, generator=None) -> Tensor:
    """``probs [..., V]`` -> ``[..., G]`` independent draws."""
    flat = probs.detach().reshape(-1, probs.shape[-1]).float().clamp_min(0)
    return torch.multinomial(flat, G, replacement=True, generator=generator).reshape(*probs.shape[:-1], G)


def _log(p: Tensor) -> Tensor:
    return p.clamp_min(1e-30).log()


def sample_arguments(scene: SceneBelief, program: ProgramBelief, used: Tensor, G: int,
                     generator=None) -> Draw:
    """``G`` complete argument sets per question, drawn from the beliefs."""
    B = program.skel_logp.shape[0]
    used = used.to(program.skel_logp.device)
    skel = _categorical(program.skel_logp.exp(), G, generator)                          # [B, G]
    laws = candidate_laws(program.slot_logp, skel)                                      # [B, G, S, V]
    slots = _categorical(laws.exp(), 1, generator)[..., 0]
    slots = torch.where(used[skel], slots, 0)
    logp = assignment_logp(program.skel_logp, program.slot_logp, used, skel, slots)

    # Scene: each object slot is one categorical over {combos, absent}; relations are Bernoullis.
    state = scene.state()                                                               # [B, K, C+1]
    states = _categorical(state, G, generator).permute(0, 2, 1)                         # [B, G, K]
    logp = logp + _log(state[:, None].expand(-1, G, -1, -1).gather(-1, states[..., None]))[..., 0].sum(-1)
    rel_p = scene.rel[:, None].expand(-1, G, *scene.rel.shape[1:])
    rel = torch.bernoulli(rel_p.detach().float(), generator=generator).to(rel_p.dtype)
    logp = logp + (rel * _log(rel_p) + (1 - rel) * _log(1 - rel_p)).flatten(2).sum(-1)
    parts = None
    if scene.parts is not None:
        drawn = _categorical(scene.parts, G, generator).movedim(-1, 1)                  # [B, G, K, NPART]
        chosen = scene.parts[:, None].expand(-1, G, *scene.parts.shape[1:]).gather(-1, drawn[..., None])
        logp = logp + _log(chosen)[..., 0].flatten(2).sum(-1)
        parts = F.one_hot(drawn, scene.parts.shape[-1]).to(state.dtype).flatten(0, 1)
    one_hot = F.one_hot(states, state.shape[-1]).to(state.dtype).flatten(0, 1)          # [B*G, K, C+1]
    sampled = SceneBelief(1 - one_hot[..., -1], one_hot[..., :-1], rel.flatten(0, 1), parts)
    return Draw(skel, slots, sampled, logp)


@torch.no_grad()
def sampled_answers(inventory, draw: Draw, part_space, space=DEFAULT_SPACE) -> Tensor:
    """``[B, G]`` answer index of each draw, ``-1`` when the program is illegal on its scene."""
    B, G = draw.skel.shape
    # The one-hot state of an absent slot is the 'absent' column, so state() is exact here.
    law = execute_programs(inventory.skeletons, draw.skel.flatten(), draw.slots.flatten(0, 1),
                           draw.scene.state(), draw.scene.rel, space, parts=draw.scene.parts,
                           part_space=part_space)
    legal = law.mass.sum(-1) > 0.5
    return torch.where(legal, law.mass.argmax(-1), -1).view(B, G)


def grpo_loss(logp: Tensor, reward: Tensor, baseline: str = "mean_center") -> Tensor:
    """Score-function loss with group-relative advantages; one on-policy update per draw."""
    advantage = predictable_advantages(reward, baseline=baseline)
    return -(advantage.detach() * logp).mean()


def belief_entropy(program: ProgramBelief, used: Tensor, parts: Tensor | None) -> Tensor:
    """Mean entropy of the learned laws: skeleton, slots (weighted by the skeleton law) and parts."""
    p_skel = program.skel_logp.exp()
    h = -(p_skel * program.skel_logp).sum(-1)
    slot_p = program.slot_logp.exp()
    h_slot = -(slot_p * program.slot_logp.clamp_min(-1e4)).sum(-1)                     # [B, (n_skel,) S]
    used = used.to(h_slot.device).to(h_slot.dtype)
    h = h + ((p_skel[..., None] * used * h_slot).sum((1, 2)) if h_slot.dim() == 3
             else (p_skel @ used * h_slot).sum(-1))
    if parts is not None and parts.numel():
        h = h.mean() + -(parts * _log(parts)).sum(-1).mean()
    return h.mean()


__all__ = ["Draw", "belief_entropy", "grpo_loss", "sample_arguments", "sampled_answers"]
