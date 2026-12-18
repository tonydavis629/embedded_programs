"""The part reader: zero-shot listings for objects, a trained head for parts, exact execution.

For a batch of questions this module builds the :class:`SceneBelief` of each image (objects from
the listing, parts from :class:`PartReadHead` on the cached crop tokens), runs the executor on the
questions' programs, and returns the answer laws. Programs come from the supervised program
side (gold during part-head training, the program head at evaluation); the part head is the
only thing the answer loss trains.
"""
from __future__ import annotations

import torch
from torch import Tensor

from embedded_programs.superclevr.program.belief_executor import AnswerLaw, execute_belief, execute_programs
from embedded_programs.superclevr.program.mean_field_executor import execute_mean_field
from embedded_programs.superclevr.program.part_belief import PartSpace
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief, argmax_scene
from embedded_programs.superclevr.reader.listing_belief import DISPLAY_TO_FINE, listing_belief
from embedded_programs.superclevr.reader.part_head import PartReadHead, gather_object_tokens


class PartReader(torch.nn.Module):
    def __init__(self, head: PartReadHead, part_space: PartSpace, space=DEFAULT_SPACE, n_slots: int = 10):
        super().__init__()
        self.head, self.part_space, self.space, self.n_slots = head, part_space, space, n_slots
        self.shape_index = {shape: i for i, (shape, _) in enumerate(part_space.universe)}

    def scene(self, images: list[int], listings: dict, cache: dict | None, device) -> SceneBelief:
        """``SceneBelief`` for a batch of images (one row per image). Without a token ``cache``
        the parts stay inherited: the listing-only system, no part reading."""
        beliefs = [listing_belief(listings[i], self.n_slots, self.space) for i in images]
        presence = torch.cat([b.presence for b in beliefs]).to(device)
        attrs = torch.cat([b.attrs for b in beliefs]).to(device)
        rel = torch.cat([b.rel for b in beliefs]).to(device)
        pairs, shapes = [], []
        for i in images:
            for k, obj in enumerate(listings[i]["objects"][: self.n_slots]):
                pairs.append((i, k))
                shapes.append(self.shape_index.get(DISPLAY_TO_FINE.get(obj["shape"], obj["shape"]), 0))
        parts = torch.zeros(len(images), self.n_slots, len(self.part_space.names), self.part_space.n_states,
                            device=device)
        parts[..., 0] = 1.0
        if pairs and cache is not None:
            tokens, positions, mask = gather_object_tokens(cache, pairs, device)
            laws = self.head(tokens, positions, mask, torch.tensor(shapes, device=device))
            rows = torch.tensor([images.index(i) for i, _ in pairs], device=device)
            slots = torch.tensor([k for _, k in pairs], device=device)
            parts = parts.index_put((rows, slots), laws)
        return SceneBelief(presence, attrs, rel, parts)

    def laws(self, scene: SceneBelief, skel_ids: Tensor, slot_ids: Tensor, skeletons, rows: Tensor,
             executor=None) -> AnswerLaw:
        """Execute each question's program on its image's belief (``rows`` maps question -> image row)."""
        state = scene.state()[rows]
        return execute_programs(skeletons, skel_ids, slot_ids, state, scene.rel[rows], self.space,
                                executor or execute_belief, scene.parts[rows], self.part_space)

    def readouts(self, scene: SceneBelief, skel_ids, slot_ids, skeletons, rows) -> dict[str, Tensor]:
        """Marginal, committed (argmax scene), and mean-field laws on the same weights."""
        with torch.no_grad():
            exact = self.laws(scene, skel_ids, slot_ids, skeletons, rows)
            committed = self.laws(argmax_scene(scene), skel_ids, slot_ids, skeletons, rows)
            mean_field = self.laws(scene, skel_ids, slot_ids, skeletons, rows, executor=execute_mean_field)
        return {"marginal": exact.mass, "committed": committed.mass, "mean_field": mean_field.mass,
                "invalid": exact.invalid, "committed_invalid": committed.invalid,
                "mean_field_invalid": mean_field.invalid}


def part_entropy(scene: SceneBelief) -> Tensor:
    """``[R]`` mean entropy (nats) of the part states of present objects' parts (the read ambiguity)."""
    p = scene.parts.clamp_min(1e-12)
    h = -(p * p.log()).sum(-1)                                              # [R, K, NPART]
    return (h.mean(-1) * scene.presence).sum(-1) / scene.presence.sum(-1).clamp_min(1)


__all__ = ["PartReader", "part_entropy"]
