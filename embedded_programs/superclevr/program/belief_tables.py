"""Tensor specialization of a fixed CLEVR skeleton to predicted argument IDs.

Vocabulary indicators are static compiler constants. Predicted filters, roles and
part names are gathered on-device; no example-dependent Python program is built.
The cell partition groups indistinguishable attribute assignments exactly.
"""
from functools import lru_cache

import torch

from embedded_programs.superclevr.program.program_inventory import filter_slot, part_filter_slot, role_slot
from embedded_programs.superclevr.data.dataset import FILTER_ATTRIBUTES
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES
from embedded_programs.compilers.scene_tables import compile_vocabulary, vocabulary_views


@lru_cache(maxsize=None)
def constants(space, part_space, device):
    """Compile public vocabulary tables once; call during model construction to warm."""
    tensors = {k: v.to(device) for k, v in compile_vocabulary(space, part_space).items()}
    return vocabulary_views(tensors, part_space)


def block_filters(skeleton, slot_ids, space, like):
    filters = constants(space, None, like.device)[0]
    slots = slot_ids.to(like.device)
    blocks = [torch.stack([filters[a][slots[:, filter_slot(b, a)]] for a in FILTER_ATTRIBUTES]).all(0)
              for b in range(skeleton.n_blocks)]
    return torch.stack(blocks, 1).to(like.dtype)


def argument_tables(skeleton, plan, slot_ids, space, like, part_space=None, *, tables=None):
    """Coarsen attribute states by tensor sort/scatter, keeping absent as the last cell."""
    slots = slot_ids.to(like.device)
    filters, combo, role_map, value_maps = (constants(space, part_space, like.device) if tables is None
                                           else vocabulary_views(tables, part_space))
    B, C = len(slots), space.n_combos
    codes = torch.zeros(B, C, dtype=torch.long, device=like.device)
    for b in range(skeleton.n_blocks):
        keep = torch.stack([filters[a][slots[:, filter_slot(b, a)]] for a in FILTER_ATTRIBUTES]).all(0)
        codes |= keep.long() << b
    offset = skeleton.n_blocks
    if plan.same_attr:
        codes |= combo[plan.same_attr] << offset
        offset += 5
    if plan.has_parts:
        codes |= combo['shape'] << offset
        offset += 5
    roles, values = [], []
    for q, owners in enumerate(plan.predicates):
        block = skeleton.nodes[skeleton.nodes[owners].inputs[0]].part_block
        roles.append(role_map[slots[:, role_slot(block)]])
        ids = {a: slots[:, part_filter_slot(block, a)] for a in PART_ATTRIBUTES}
        values.append(torch.stack([value_maps[a][ids[a]] for a in PART_ATTRIBUTES], -1))
        match = torch.stack([filters[a][ids[a]] for a in PART_ATTRIBUTES]).all(0)
        codes |= match.long() << (offset + q)
    sorted_codes, order = codes.sort(1)
    first = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=like.device),
                       sorted_codes[:, 1:] != sorted_codes[:, :-1]], 1)
    sorted_cells = first.long().cumsum(1) - 1
    # One shape synchronization sizes a tensor; argument semantics stay on-device.
    n_cells = int(sorted_cells[:, -1].max()) + 1
    cell_of_combo = torch.empty_like(order).scatter_(1, order, sorted_cells)
    cells = codes.new_zeros(B, n_cells).scatter_(1, cell_of_combo, codes)
    live = torch.arange(n_cells, device=like.device)[None] <= sorted_cells[:, -1:]
    block = ((cells[:, None] >> torch.arange(skeleton.n_blocks, device=like.device)[None, :, None]) & 1)
    block = torch.nn.functional.pad((block * live[:, None]).to(like.dtype), (0, 1))
    bit = skeleton.n_blocks
    same = (cells >> bit) & 31 if plan.same_attr else torch.full_like(cells, -1)
    bit += 5 if plan.same_attr else 0
    shape = (cells >> bit) & 31 if plan.has_parts else torch.full_like(cells, -1)
    bit += 5 if plan.has_parts else 0
    body = torch.stack([((cells >> (bit + q)) & 1) * live for q in range(len(plan.predicates))], 1) \
        if plan.predicates else codes.new_zeros(B, 0, n_cells)
    return {'cells': cell_of_combo, 'block': block,
            'same': torch.nn.functional.pad(same.masked_fill(~live, -1), (0, 1), value=-1),
            'shape': torch.nn.functional.pad(shape.masked_fill(~live, -1), (0, 1), value=-1),
            'body': torch.nn.functional.pad(body.to(like.dtype), (0, 1)),
            'roles': torch.stack(roles, 1) if roles else codes.new_zeros(B, 0),
            'values': torch.stack(values, 1) if values else codes.new_zeros(B, 0, len(PART_ATTRIBUTES)),
            'N': n_cells + 1}
