"""NS-CL-style mean-field execution: the approximation the exact executor is compared against.

Every set is a vector of per-slot marginal memberships ``p[R, K]`` and every object a
distribution over slots. Filters multiply by each slot's probability of passing, ``unique``
turns memberships into an object distribution, ``relate`` is ``obj @ r``, ``query`` reads the
object's attribute law, ``count`` is Poisson-binomial on the marginals. Correlations between
nodes are dropped: a queried object's attribute law is not conditioned on it having passed
the filters, and a slot's membership in two sets is treated as independent.

It is vertex-exact (one-hot scenes give ``executor.py``'s answer, with the same legality
convention: ``unique`` keeps weight ``P(exactly one member)``), but not the pushforward.
Same interface as :func:`...belief_executor.execute_belief`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from embedded_programs.core.discrete_aggregate import mass_count_dp
from embedded_programs.core.soft_logic import pick_one
from embedded_programs.superclevr.program.belief_executor import N_ANSWERS, AnswerLaw, answer_indices, block_filters
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import B_MAX, PART_FILTER_VALUES, R_MAX, Skeleton, key_slot, part_filter_slot, role_slot
from embedded_programs.superclevr.program.programs import ANY_ROLE, VALUE_DOMAINS
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES, PART_KEYS
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, AttributeSpace


def _part_marginals(parts, part_space, attrs, space, laws):
    """Mean-field part reads: per (slot, part) the marginal attribute law, inherited parts taking
    the body's marginal, and per slot the marginal probability that the shape owns each part."""
    R, K, NPART, S = parts.shape
    table = torch.as_tensor(part_space.value_table, device=parts.device)
    shape_marginal = laws("shape")                                                            # [R, K, n_shapes]
    owns = torch.as_tensor([[p in members for p in range(NPART)] for _, members in part_space.universe],
                           dtype=parts.dtype, device=parts.device)                             # [n_shapes, NPART]
    has_part = shape_marginal @ owns                                                          # [R, K, NPART]
    law_of = {}
    for a, (attribute, vals) in enumerate(part_space.attributes):
        onehot = torch.nn.functional.one_hot(table[a].clamp_min(0), len(vals)).to(parts.dtype)
        onehot[0] = 0
        law_of[attribute] = parts @ onehot + parts[..., :1] * laws(attribute)[:, :, None, :]   # [R, K, NPART, V]
    return has_part, law_of


def execute_mean_field(skeleton: Skeleton, slot_ids: Tensor, state: Tensor, rel: Tensor,
                       space: AttributeSpace = DEFAULT_SPACE, parts: Tensor | None = None,
                       part_space=None) -> AnswerLaw:
    R, K, C1 = state.shape
    combos, present = state[..., :C1 - 1], 1 - state[..., -1]              # [R, K, C], [R, K]
    attrs = combos / present.clamp_min(1e-12)[..., None]                   # attribute law given present
    passes = torch.einsum("rkc,rbc->rbk", attrs, block_filters(skeleton.key, slot_ids, space, state))
    relations = slot_ids[:, 4 * B_MAX: 4 * B_MAX + R_MAX].to(state.device)
    off_diagonal = 1 - torch.eye(K, dtype=state.dtype, device=state.device)
    laws = lambda attr: attrs @ space.attribute_marginal_matrix(attr, state.dtype, state.device)  # noqa: E731
    if parts is not None:
        part_space = part_space or default_part_space(space)
        has_part, part_laws = _part_marginals(parts, part_space, attrs, space, laws)
        roles = torch.tensor([part_space.role_names.index(r) for r in part_space.roles], device=state.device)
        key_index = {key: [p for p, k in enumerate(part_space.keys) if k == key] for key in set(part_space.keys)}
    legal = state.new_ones(R)
    values: dict[int, Tensor] = {}
    mass = state.new_zeros(R, N_ANSWERS)
    slot_rows = slot_ids.tolist()
    for n, node in enumerate(skeleton.nodes):
        f, args = node.function, [values.get(i) for i in node.inputs]
        if f == "parts_role":                                            # [R, K, NPART] part memberships
            rows = []
            for r, row in enumerate(slot_rows):
                role = VALUE_DOMAINS["parts_role"][row[role_slot(node.part_block)]]
                ok = torch.ones(len(part_space.names), dtype=state.dtype, device=state.device) if role == ANY_ROLE \
                    else (roles == part_space.role_names.index(role)).to(state.dtype)
                keep = args[0][r][:, None] * has_part[r] * ok[None, :]
                for attribute in PART_ATTRIBUTES:
                    v = row[part_filter_slot(node.part_block, attribute)]
                    if v:
                        value = dict(part_space.attributes)[attribute].index(PART_FILTER_VALUES[attribute][v - 1])
                        keep = keep * part_laws[attribute][r][..., value]
                rows.append(keep)
            out = torch.stack(rows)
        elif f == "owners":
            out = 1 - (1 - args[0]).prod(-1)                                   # any part of the object
        elif f == "part_of":
            indices = [torch.tensor(key_index[PART_KEYS[row[key_slot(node.part_of)]]], device=state.device)
                       for row in slot_rows]
            has = torch.stack([has_part[r][:, index].sum(-1) for r, index in enumerate(indices)])
            legal = legal * (args[0] * has).sum(-1)
            out = (args[0], indices)
        elif f.startswith("query_p"):
            attribute = f.removeprefix("query_p")
            probs, indices = args[0]
            out = torch.stack([probs[r] @ part_laws[attribute][r][:, index].sum(1) for r, index in enumerate(indices)])
        elif f == "scene":
            out = present
        elif f == "relate":
            r = rel.gather(3, relations[:, node.relate, None, None, None].expand(R, K, K, 1)).squeeze(3)
            out = present * torch.einsum("rj,rjk->rk", args[0], r * off_diagonal)
        elif f.startswith("same_"):
            law = laws(f.removeprefix("same_"))                                     # [R, K, V]
            agree = torch.einsum("rjv,rkv->rjk", law, law) * off_diagonal
            out = present * torch.einsum("rj,rjk->rk", args[0], agree)
        elif f == "union":
            out = args[0] + args[1] - args[0] * args[1]
        elif f == "intersect":
            out = args[0] * args[1]
        elif f == "unique":
            p = args[0]
            weight = torch.stack([pick_one(p * (torch.arange(K, device=p.device) == j), 1 - p)
                                  for j in range(K)], -1)                           # P(only j)
            total = weight.sum(-1)
            legal = legal * total
            # a set with (numerically) no member yields no object, not a blown-up ratio
            out = torch.where(total[:, None] > 1e-9, weight / total.clamp_min(1e-9)[:, None], torch.zeros_like(weight))
        elif f == "count":
            out = mass_count_dp(args[0], 1 - args[0])                              # [R, K+1]
        elif f == "exist":
            out = 1 - (1 - args[0]).prod(-1)
        elif f.startswith("query_"):
            out = torch.einsum("rj,rjv->rv", args[0], laws(f.removeprefix("query_")))
        elif f in ("equal_integer", "less_than", "greater_than"):
            i = torch.arange(K + 1, device=state.device)
            test = {"equal_integer": i[:, None] == i, "less_than": i[:, None] < i,
                    "greater_than": i[:, None] > i}[f]
            joint = args[0][:, :, None] * args[1][:, None, :]
            out = (joint * test).sum((1, 2))
        elif f.startswith("equal_"):
            out = (args[0] * args[1]).sum(-1)
        else:
            raise AssertionError(f)
        if node.block is not None and not isinstance(out, tuple):
            out = (out * passes[:, node.block]).clamp(0, 1)          # memberships stay probabilities
        values[n] = out
    root = skeleton.nodes[-1].function
    out = values[len(skeleton.nodes) - 1]
    if root == "count":
        law = mass.index_add(1, torch.arange(2, 3 + K, device=mass.device), out)
    elif root.startswith("query_"):
        attribute = root.removeprefix("query_p") if root.startswith("query_p") else root.removeprefix("query_")
        law = mass.index_add(1, answer_indices(space, attribute, mass.device), out)
    else:                                                                     # boolean roots
        law = torch.stack([1 - out, out], 1) @ torch.eye(2, N_ANSWERS, dtype=mass.dtype, device=mass.device)
    law = law * legal[:, None]
    return AnswerLaw(law, 1 - law.sum(-1))


__all__ = ["execute_mean_field"]
