"""Scene beliefs: K independent object slots, each absent or one joint attribute combo, plus
independent pairwise relation Bernoullis.

This is the factorization the belief executor declares. A slot's state is one categorical
over ``{combos, absent}`` = ``[e * a, 1 - e]``; relation ``r[j, k, rel]`` is the probability
that slot ``k`` is ``rel`` of slot ``j`` (CLEVR's ``relationships[rel][j]`` contains ``k``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from embedded_programs.superclevr.program.programs import RELATIONS, attribute_matches
from embedded_programs.superclevr.data.dataset import SCENE_ATTRIBUTES


@dataclass(frozen=True)
class AttributeSpace:
    """Named attributes and their values; combos are the row-major product in this order."""

    attributes: tuple[tuple[str, tuple[str, ...]], ...]

    @classmethod
    def of(cls, values: dict[str, tuple[str, ...]]) -> "AttributeSpace":
        return cls(tuple((name, tuple(v)) for name, v in values.items()))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.attributes)

    def values(self, attribute: str) -> tuple[str, ...]:
        return dict(self.attributes)[attribute]

    @cached_property
    def combos(self) -> np.ndarray:
        """``[C, A]`` value index of every attribute for every combo."""
        return np.array(list(itertools.product(*(range(len(v)) for _, v in self.attributes))),
                        dtype=np.int64).reshape(-1, len(self.attributes))

    @property
    def n_combos(self) -> int:
        return len(self.combos)

    def combo_attribute(self, attribute: str) -> np.ndarray:
        """``[C]`` value index of ``attribute``."""
        return self.combos[:, self.names.index(attribute)]

    def indicator(self, attribute: str, value: str | None) -> np.ndarray:
        """``[C]`` bool: which combos pass ``filter_attribute(value)``; ``None`` is ``any``."""
        if value is None:
            return np.ones(self.n_combos, dtype=bool)
        hits = np.array([attribute_matches(attribute, value, v) for v in self.values(attribute)])
        return hits[self.combo_attribute(attribute)]

    def attribute_marginal_matrix(self, attribute: str, dtype=torch.float32, device=None) -> Tensor:
        """``[C, V]`` one-hot map from a combo to its value of ``attribute``."""
        index = torch.as_tensor(self.combo_attribute(attribute), device=device)
        return torch.nn.functional.one_hot(index, len(self.values(attribute))).to(dtype)

    def combo_index(self, obj: dict) -> int:
        index = 0
        for name, values in self.attributes:
            index = index * len(values) + values.index(obj[name])
        return index


DEFAULT_SPACE = AttributeSpace.of(SCENE_ATTRIBUTES)


class SceneBelief(NamedTuple):
    presence: Tensor          # [R, K]
    attrs: Tensor             # [R, K, C] rows on the simplex
    rel: Tensor               # [R, K, K, len(RELATIONS)]
    parts: Tensor | None = None   # [R, K, NPART, S] per-part states (see ``part_belief``)

    def state(self) -> Tensor:
        """``[R, K, C + 1]``: each slot's one categorical over combos then absent."""
        e = self.presence[..., None]
        return torch.cat([e * self.attrs, 1 - e], dim=-1)

    def index(self, rows) -> "SceneBelief":
        return SceneBelief(self.presence[rows], self.attrs[rows], self.rel[rows],
                           None if self.parts is None else self.parts[rows])

    @property
    def n_slots(self) -> int:
        return self.presence.shape[1]


def one_hot_scene(scene: dict, n_slots: int, space: AttributeSpace = DEFAULT_SPACE,
                  dtype=torch.float32, device=None, part_space=None) -> SceneBelief:
    """A vertex belief for a known scene (objects fill the first slots, the rest are absent).
    With ``part_space`` the per-part states are filled from the scene's colored parts."""

    objects = scene["objects"]
    assert len(objects) <= n_slots
    presence = torch.zeros(1, n_slots, dtype=dtype, device=device)
    attrs = torch.zeros(1, n_slots, space.n_combos, dtype=dtype, device=device)
    attrs[0, :, 0] = 1                                      # absent slots still hold a valid law
    rel = torch.zeros(1, n_slots, n_slots, len(RELATIONS), dtype=dtype, device=device)
    for i, obj in enumerate(objects):
        presence[0, i] = 1
        attrs[0, i] = 0
        attrs[0, i, space.combo_index(obj)] = 1
    for r, name in enumerate(RELATIONS):
        for j, targets in enumerate(scene["relationships"][name]):
            rel[0, j, list(targets), r] = 1
    parts = None
    if part_space is not None:
        from embedded_programs.superclevr.program.part_belief import one_hot_parts
        parts = one_hot_parts(scene, n_slots, part_space, dtype, device)
    return SceneBelief(presence, attrs, rel, parts)


def argmax_scene(belief: SceneBelief) -> SceneBelief:
    """The committed scene: presence > 0.5, argmax combo, relation > 0.5, argmax part states."""

    attrs = torch.nn.functional.one_hot(belief.attrs.argmax(-1), belief.attrs.shape[-1])
    parts = None
    if belief.parts is not None:
        parts = torch.nn.functional.one_hot(belief.parts.argmax(-1), belief.parts.shape[-1]).to(belief.attrs.dtype)
    return SceneBelief((belief.presence > 0.5).to(belief.attrs.dtype), attrs.to(belief.attrs.dtype),
                       (belief.rel > 0.5).to(belief.attrs.dtype), parts)


def scene_dict(belief: SceneBelief, row: int = 0, space: AttributeSpace = DEFAULT_SPACE, part_space=None) -> dict:
    """A committed belief as a CLEVR scene dict (present slots only), for the discrete executor.
    With ``part_space`` the colored parts of each object are written out too."""

    committed = argmax_scene(belief.index(slice(row, row + 1)))
    keep = committed.presence[0].nonzero().flatten().tolist()
    objects = []
    for k in keep:
        values = space.combos[int(committed.attrs[0, k].argmax())]
        obj = {name: vals[i] for (name, vals), i in zip(space.attributes, values)}
        if part_space is not None and committed.parts is not None:
            obj["parts"] = {}
            for p in part_space.universe_of(obj["shape"]):
                state = int(committed.parts[0, k, p].argmax())
                if state:
                    combo = part_space.combos[state - 1]
                    obj["parts"][part_space.names[p]] = {a: vals[i] for (a, vals), i in zip(part_space.attributes, combo)}
        objects.append(obj)
    relationships = {name: [[keep.index(t) for t in keep if committed.rel[0, j, t, r] > 0 and t != j]
                            for j in keep] for r, name in enumerate(RELATIONS)}
    return {"objects": objects, "relationships": relationships}


def _entropy(p: Tensor, dim: int = -1) -> Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(dim)


def scene_entropy(belief: SceneBelief) -> Tensor:
    """``[R]`` total entropy (nats) of the slot states; relations are reported separately."""
    return _entropy(belief.state()).sum(-1)


def relation_entropy(belief: SceneBelief) -> Tensor:
    """``[R]`` mean Bernoulli entropy over ordered pairs of distinct slots, weighted by presence."""
    r = belief.rel.clamp(1e-6, 1 - 1e-6)
    h = -(r * r.log() + (1 - r) * (1 - r).log()).mean(-1)                  # [R, K, K]
    e = belief.presence
    w = e[:, :, None] * e[:, None, :] * (1 - torch.eye(e.shape[1], device=e.device, dtype=e.dtype))
    return (h * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-6)


__all__ = ["AttributeSpace", "DEFAULT_SPACE", "SceneBelief", "argmax_scene", "one_hot_scene",
           "relation_entropy", "scene_dict", "scene_entropy"]
