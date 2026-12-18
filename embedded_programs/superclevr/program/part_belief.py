"""Per-part beliefs and the exact per-object events they induce.

An object of shape ``s`` has the fixed part universe ``PARTS_BY_SHAPE[s]``. The reader holds, for
every (object slot, part name), one categorical over ``{inherited, colored with attributes}``:
state 0 means the part has the body's color, material and size; state ``1 + i`` means the part
is colored with combination ``i`` of the part attribute values. Parts are independent of each
other and of the object's own attributes.

Three quantities are needed by the executor and all are multilinear in the declared simplexes:

* :func:`pass_joint` — for predicates ``q = (role, attribute, value)`` the joint law of the bits
  "object has a part of that role with that attribute value". A part satisfies ``q`` when it has
  the role and either is colored with the value or is inherited and the body has the value; the
  object satisfies ``q`` if any part does. The joint over all predicates is an OR over parts of
  each part's pattern law, computed by a DP over pattern bitmasks.
* :func:`query_factors` — for one named part: its colored mass by value and its inherited mass,
  from which the attribute law is ``S * colored + inherited * Q_body``. A shape without that
  part contributes nothing (the pick is invalid, like a failed ``unique``).
* :func:`pair_joint` — the joint law of two queried values on the same object, for ``equal_*``
  when both picks land on one object (two parts may differ; two inherited parts never do).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
import torch
from torch import Tensor

from embedded_programs.superclevr.program.scene_belief import AttributeSpace
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES, PARTS_BY_SHAPE, part_key, part_role


@dataclass(frozen=True)
class PartSpace:
    names: tuple[str, ...]                                # part index -> fine name
    universe: tuple[tuple[str, tuple[int, ...]], ...]     # (shape, part indices) in shape order
    attributes: tuple[tuple[str, tuple[str, ...]], ...]   # part attributes and their values

    @classmethod
    def build(cls, shapes, attributes, parts_by_shape=None) -> "PartSpace":
        parts_by_shape = PARTS_BY_SHAPE if parts_by_shape is None else parts_by_shape
        names = tuple(sorted({p for s in shapes for p in parts_by_shape[s]}))
        index = {n: i for i, n in enumerate(names)}
        universe = tuple((s, tuple(index[p] for p in parts_by_shape[s])) for s in shapes)
        return cls(names, universe, tuple((a, tuple(v)) for a, v in attributes))

    @cached_property
    def combos(self) -> np.ndarray:
        """``[n_colored, A]`` value index per attribute for every colored state."""
        return np.array(list(itertools.product(*(range(len(v)) for _, v in self.attributes))),
                        dtype=np.int64).reshape(-1, len(self.attributes))

    @property
    def n_states(self) -> int:
        return 1 + len(self.combos)

    @property
    def max_parts(self) -> int:
        return max(len(parts) for _, parts in self.universe)

    def universe_of(self, shape: str) -> tuple[int, ...]:
        return dict(self.universe)[shape]

    def state_index(self, attrs: dict[str, str]) -> int:
        index = 0
        for name, values in self.attributes:
            index = index * len(values) + values.index(attrs[name])
        return 1 + index

    @cached_property
    def value_table(self) -> np.ndarray:
        """``[A, n_states]`` value index of each attribute per state (-1 for inherited)."""
        return np.concatenate([-np.ones((len(self.attributes), 1), dtype=np.int64), self.combos.T], 1)

    @cached_property
    def roles(self) -> tuple[str, ...]:
        return tuple(part_role(n) for n in self.names)

    @cached_property
    def role_names(self) -> tuple[str, ...]:
        """Sorted distinct roles; predicate role indices refer to this order."""
        return tuple(sorted(set(self.roles)))

    @cached_property
    def keys(self) -> tuple[str, ...]:
        return tuple(part_key(n) for n in self.names)

    @cached_property
    def slots(self) -> np.ndarray:
        """``[n_shapes, max_parts]`` part index at each position of each shape's list (-1 pad)."""
        table = -np.ones((len(self.universe), self.max_parts), dtype=np.int64)
        for s, (_, members) in enumerate(self.universe):
            table[s, :len(members)] = members
        return table

    def key_part_of_shape(self, key: str) -> np.ndarray:
        """``[n_shapes]`` index of the part named ``key`` in each shape (-1 if absent)."""
        out = -np.ones(len(self.universe), dtype=np.int64)
        for s, (_, members) in enumerate(self.universe):
            for p in members:
                if self.keys[p] == key:
                    out[s] = p
        return out


def default_part_space(space: AttributeSpace) -> PartSpace:
    return PartSpace.build(space.values("shape"), [(a, space.values(a)) for a in PART_ATTRIBUTES])


def one_hot_parts(scene: dict, n_slots: int, part_space: PartSpace, dtype=torch.float32, device=None) -> Tensor:
    """``[1, K, NPART, S]`` vertex part beliefs of a known scene (absent slots: all inherited)."""
    parts = torch.zeros(1, n_slots, len(part_space.names), part_space.n_states, dtype=dtype, device=device)
    parts[..., 0] = 1
    index = {n: i for i, n in enumerate(part_space.names)}
    for k, obj in enumerate(scene["objects"]):
        for name, attrs in obj.get("parts", {}).items():
            if name in index and name in PARTS_BY_SHAPE.get(obj["shape"], ()):
                parts[0, k, index[name], 0] = 0
                parts[0, k, index[name], part_space.state_index(attrs)] = 1
    return parts


def _or_table(n_bits: int, dtype, device) -> Tensor:
    """``[M, M, M]`` one-hot of ``a | b`` for bitmasks ``a, b`` (``M = 2^n_bits``)."""
    M = 1 << n_bits
    a, b = torch.meshgrid(torch.arange(M, device=device), torch.arange(M, device=device), indexing="ij")
    return torch.nn.functional.one_hot(a | b, M).to(dtype)


def pass_joint(parts: Tensor, part_space: PartSpace, roles: Tensor, values: Tensor, shape_of_cell: Tensor,
               body_match: Tensor, *, tables=None) -> Tensor:
    """``[R, K, N, 2^Q]`` joint law of the predicate bits per object slot and cell.

    ``parts [R, K, NPART, S]``; per row and predicate: ``roles [R, Q]`` (index into the sorted
    distinct roles of ``part_space``, -1 = any role) and ``values [R, Q, A]`` (a value index per
    part attribute, -1 = no test; a predicate is the conjunction of its tests); ``shape_of_cell
    [R, N]`` (index into ``part_space.universe``, -1 where unresolved, which never passes);
    ``body_match [R, Q, N]`` 0/1: does the body of a combo in the cell pass the predicate's tests."""
    R, K, NPART, S = parts.shape
    Q, N = roles.shape[1], shape_of_cell.shape[1]
    M = 1 << Q
    device, dtype = parts.device, parts.dtype
    tables = part_constants(part_space, device) if tables is None else tables
    part_roles = tables['part_roles']
    role_ok = ((roles[:, :, None] == part_roles[None, None]) | (roles[:, :, None] < 0)).to(dtype)  # [R, Q, NPART]
    table = tables['part_values']                                                               # [A, S]
    tested = (table[None, None] == values[..., None]) | (values[..., None] < 0)                     # [R, Q, A, S]
    sat_colored = tested.all(2).to(dtype)                                                          # [R, Q, S]
    sat_colored[..., 0] = 0
    weights = (2 ** torch.arange(Q, device=device)).to(dtype)
    # pattern of every colored state per part (cell independent)
    pattern = torch.einsum("rqp,rqs,q->rps", role_ok, sat_colored, weights).long()                 # [R, NPART, S]
    law_colored = torch.zeros(R, K, NPART, M, dtype=dtype, device=device)
    law_colored.scatter_add_(3, pattern[:, None].expand(R, K, NPART, S), parts)
    law_colored[..., 0] -= parts[..., 0]                    # state 0 is inherited, handled per cell
    # inherited pattern per (cell, part): predicates whose role matches and whose value the body has
    slots = tables['part_slots']                                                                 # [n_shapes, P]
    P = slots.shape[1]
    cell_parts = torch.where(shape_of_cell[..., None] >= 0, slots[shape_of_cell.clamp_min(0)], -1)  # [R, N, P]
    valid = cell_parts >= 0
    part_index = cell_parts.clamp_min(0)
    inherited_bits = role_ok.gather(2, part_index.reshape(R, 1, -1).expand(R, Q, -1)).reshape(R, Q, N, P)
    inherited_bits = inherited_bits * body_match[..., None]
    pattern_inherited = torch.einsum("rqnp,q->rnp", inherited_bits, weights).long()                # [R, N, P]
    or_table = _or_table(Q, dtype, device)
    dist = torch.zeros(R, K, N, M, dtype=dtype, device=device)
    dist[..., 0] = 1
    for j in range(P):
        idx = part_index[:, :, j]                                                                 # [R, N]
        law = law_colored.gather(2, idx[:, None, :, None].expand(R, K, N, M))
        inherited = parts[..., 0].gather(2, idx[:, None, :].expand(R, K, N))
        law = law.scatter_add(3, pattern_inherited[:, None, :, j, None].expand(R, K, N, 1), inherited[..., None])
        empty = torch.zeros(M, dtype=dtype, device=device)
        empty[0] = 1
        law = torch.where(valid[:, None, :, j, None], law, empty)
        dist = torch.einsum("rkna,rknb,abm->rknm", dist, law, or_table)
    return dist


def query_factors(parts: Tensor, part_space: PartSpace, key: str, attribute: str, shape_of_cell: Tensor
                  ) -> tuple[Tensor, Tensor]:
    """``(colored [R, K, N, V], inherited [R, K, N])`` of the part named ``key`` per cell: the
    colored mass by value and the inherited mass, both zero where the cell's shape lacks it."""
    from embedded_programs.superclevr.data.parts import PART_KEYS
    keys = torch.full((len(parts),), PART_KEYS.index(key), dtype=torch.long, device=parts.device)
    return query_factors_ids(parts, part_space, keys, attribute, shape_of_cell)


@lru_cache(maxsize=None)
def part_constants(part_space, device):
    """The same compiler emits both eager and ahead-of-time part tables."""
    from embedded_programs.compilers.scene_tables import compile_parts
    return {k: v.to(device) for k, v in compile_parts(part_space).items()}


def query_factors_ids(parts, part_space, keys, attribute, shape_of_cell, *, tables=None):
    """Tensor part-name IDs select the compiled public shape/part table."""
    R, K, NPART, S = parts.shape
    N = shape_of_cell.shape[1]
    column = [a for a, _ in part_space.attributes].index(attribute)
    V = len(part_space.attributes[column][1])
    tables = part_constants(part_space, parts.device) if tables is None else tables
    per_shape = tables['part_keys'][keys]
    index = torch.where(shape_of_cell >= 0, per_shape.gather(1, shape_of_cell.clamp_min(0)), -1)
    present = (index >= 0).to(parts.dtype)
    onehot = tables['part_query_' + attribute].to(parts.dtype)
    colored = (parts @ onehot).gather(2, index.clamp_min(0)[:, None, :, None].expand(R, K, N, V))
    inherited = parts[..., 0].gather(2, index.clamp_min(0)[:, None, :].expand(R, K, N))
    return colored * present[:, None, :, None], inherited * present[:, None]


def query_mass(colored: Tensor, inherited: Tensor, S: Tensor, Q_body: Tensor) -> Tensor:
    """``[R, K, N, V]`` mass of (slot in cell, queried value): ``S * colored + inherited * Q_body``."""
    return S[..., None] * colored + inherited[..., None] * Q_body


def pair_joint(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], S: Tensor, Q_body: Tensor) -> Tensor:
    """``[R, K, N, V, V]`` joint mass of the two queried values on the same object slot.

    Each query is ``(colored [R,K,N,V], inherited [R,K,N])``; an object-attribute query is
    ``(0, 1)``. Two inherited reads share the body's value, so they sit on the diagonal."""
    ca, ia = a
    cb, ib = b
    V = Q_body.shape[-1]
    eye = torch.eye(V, dtype=S.dtype, device=S.device)
    return (S[..., None, None] * ca[..., :, None] * cb[..., None, :]
            + ia[..., None, None] * Q_body[..., :, None] * cb[..., None, :]
            + ib[..., None, None] * ca[..., :, None] * Q_body[..., None, :]
            + (ia * ib)[..., None, None] * Q_body[..., :, None] * eye)


__all__ = ["PartSpace", "default_part_space", "one_hot_parts", "pair_joint", "pass_joint", "query_factors", "query_factors_ids",
           "query_mass"]
