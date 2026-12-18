"""Program beliefs and the exact answer law over candidate programs.

A :class:`ProgramBelief` from the program head and a :class:`...clevr.scene_belief.SceneBelief`
(from the zero-shot listing and the part reader) give an answer law that is a mixture over
candidate programs, each executed exactly on the scene belief:

    P(y) = sum_{programs i in candidates} pi_i * P(y and legal | program i, scene belief)

``pi_i`` is the joint (skeleton x slots) probability; the candidate set is the top-``k`` joint
assignments, plus the best assignment of every skeleton the top-``k`` misses whose probability
is at least ``cover_min`` (at most ``cover`` of them). Coverage matters early: top-``k`` alone
holds only the shortest skeletons (fewest slots), so longer ones would never receive an
answer gradient. It costs nothing once the skeleton law is sharp. Any candidate subset gives
a lower bound on the full mixture; ``captured`` (the sum of ``pi_i``) says how tight it is.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from embedded_programs.superclevr.program.belief_executor import N_ANSWERS, execute_belief, execute_programs
from embedded_programs.superclevr.program.program_inventory import Inventory, assignment_logp, candidate_laws, top_k_assignments
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief


class ProgramBelief(NamedTuple):
    skel_logp: Tensor       # [B, n_skeletons]
    slot_logp: Tensor       # [B, N_SLOTS, V_MAX] or per skeleton [B, n_skel, N_SLOTS, V_MAX]; -inf off vocabulary


class Mixture(NamedTuple):
    mass: Tensor            # [B, 46]
    invalid: Tensor         # [B]
    captured: Tensor        # [B] total candidate weight
    skel_ids: Tensor        # [B, M]
    slot_ids: Tensor        # [B, M, N_SLOTS]
    weight: Tensor          # [B, M] (0 for unused candidate positions)
    executed: int = 0       # candidate programs run (one exact scene-law execution each)


def program_candidates(program: ProgramBelief, used: Tensor, k: int, cover: int = 0, cover_min: float = 0.0,
                       explore: Tensor | None = None, sample: int = 0, generator=None):
    """Top-``k`` joint assignments; then the best assignment of each of the ``cover`` most
    probable skeletons with probability >= ``cover_min``; then of each ``explore`` skeleton (ids
    shared by the batch, training only). With ``sample`` > 0 every covered or explored skeleton is
    also executed with ``sample`` perturbed assignments: the argmax arguments with one slot
    redrawn from its law (a local move; redrawing every slot at once almost never lands on a
    program that explains the answer). The answer loss can only credit an argument value that is
    executed, and the argmax arguments alone never contain a value the head has not learned yet.
    A candidate present twice (same skeleton, same used slots) is kept once.
    -> ``(skel_ids, slot_ids, logp, valid)``."""
    used = used.to(program.slot_logp.device)
    skel_ids, slot_ids, _ = top_k_assignments(program.skel_logp, program.slot_logp, used, k)
    valid = torch.ones_like(skel_ids, dtype=torch.bool)
    S, V = program.slot_logp.shape[-2:]
    B = program.skel_logp.shape[0]
    shared = program.slot_logp.dim() == 3
    best = program.slot_logp.argmax(-1)                                                  # [B, S] or [B, n_skel, S]
    extras = []
    if cover:
        top_logp, top = program.skel_logp.topk(min(cover, used.shape[0]), dim=-1)         # [B, c]
        extras.append((top, top_logp.exp() >= cover_min))
    if explore is not None and len(explore):
        ids = explore.to(skel_ids.device).expand(B, -1)
        extras.append((ids, torch.ones_like(ids, dtype=torch.bool)))
    draws = []                                                                            # like ``best`` each
    if sample:
        with torch.no_grad():
            probs = program.slot_logp.exp().reshape(-1, V)
            drawn = torch.multinomial(probs, sample, replacement=True, generator=generator)
            drawn = drawn.reshape(*best.shape, sample)
            which = torch.randint(S, (*best.shape[:-1], sample), generator=generator, device=probs.device)
        for i in range(sample):
            values = best.clone()
            values.scatter_(-1, which[..., i:i + 1], drawn[..., i].gather(-1, which[..., i:i + 1]))
            draws.append(values)
    for ids, keep in extras:
        for values in (best, *draws):
            chosen = values[:, None] if shared else values.gather(1, ids[..., None].expand(-1, -1, S))
            candidate_slots = torch.where(used[ids], chosen, 0)                             # [B, c, S]
            same_skel = ids[:, :, None] == skel_ids[:, None, :]                             # [B, c, M]
            same_slots = (candidate_slots[:, :, None] == slot_ids[:, None]).all(-1)
            present = (same_skel & same_slots & valid[:, None, :]).any(-1)
            skel_ids = torch.cat([skel_ids, ids], 1)
            slot_ids = torch.cat([slot_ids, candidate_slots], 1)
            valid = torch.cat([valid, keep & ~present], 1)
    logp = assignment_logp(program.skel_logp, program.slot_logp, used, skel_ids, slot_ids)
    return skel_ids, slot_ids, logp, valid


def mixture_law(inventory: Inventory, scene: SceneBelief, program: ProgramBelief, *, k: int,
                cover: int = 0, cover_min: float = 0.0, explore: Tensor | None = None,
                executor=execute_belief, space=DEFAULT_SPACE, rows: Tensor | None = None,
                part_space=None, sample: int = 0) -> Mixture:
    """``rows`` maps each question to its image's row of ``scene`` (default: one scene per
    question); a scene with part laws needs its ``part_space``; ``sample`` adds sampled argument
    assignments per covered skeleton (training only)."""
    skel_ids, slot_ids, logp, valid = program_candidates(program, inventory.used, k, cover, cover_min, explore, sample)
    b, m = valid.nonzero(as_tuple=True)
    scene = scene if rows is None else scene.index(rows)
    state = scene.state()
    law = execute_programs(inventory.skeletons, skel_ids[b, m], slot_ids[b, m], state[b],
                           scene.rel[b], space, executor, None if scene.parts is None else scene.parts[b], part_space)
    w = logp[b, m].exp()
    B = skel_ids.shape[0]
    mass = state.new_zeros(B, N_ANSWERS).index_add(0, b, w[:, None] * law.mass)
    invalid = state.new_zeros(B).index_add(0, b, w * law.invalid)
    captured = state.new_zeros(B).index_add(0, b, w)
    weight = state.new_zeros(valid.shape).index_put((b, m), w)
    return Mixture(mass, invalid, captured, skel_ids, slot_ids, weight, len(b))


__all__ = ["Mixture", "ProgramBelief", "mixture_law", "program_candidates"]
