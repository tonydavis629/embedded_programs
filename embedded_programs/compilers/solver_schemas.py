"""Readable, self-contained solver schemas; file I/O is compilation-time only."""
from pathlib import Path


def gsm8k_schema(*, n_slots=29, max_ops=10, top_k=32, k_in=None, n_ops=6):
    """Arithmetic solver boundary: leaves already include the adapter's constant bank.

    Paper defaults are 16 text-number slots + 3 constant slots + 10 scratch slots.
    The first four operation coordinates compute values; INIT/NOOP retain state.
    Numeric precision and failure conventions are those of the canonical kernels.
    """
    from embedded_programs.compilers.arithmetic_program import OPERATIONS

    if not 4 <= n_ops <= len(OPERATIONS):
        raise ValueError('the arithmetic operation vocabulary supports four to six entries')
    return {'task': 'gsm8k', 'algorithm': 'sparse_arithmetic_registers',
            'operations': list(OPERATIONS[:n_ops]), 'n_slots': int(n_slots), 'max_ops': int(max_ops),
            'top_k': int(top_k), 'k_in': int(top_k if k_in is None else k_in)}


def satbench_schema(*, n_max=130, m_max=130, k_max=9, d_max=5, max_steps=31):
    """Bounded DPLL over signed-literal CNF registers; defaults match the paper.

    The formula beam belongs to the existing reader. This schema declares the
    fixed search circuit that every retained formula and committed read uses.
    """
    return {'task': 'satbench', 'algorithm': 'bounded_dpll', 'n_max': int(n_max),
            'm_max': int(m_max), 'k_max': int(k_max), 'd_max': int(d_max),
            'max_steps': int(d_max if max_steps is None else max_steps)}


def cub_schema(db, *, rule='tool', floor=1e-3):
    """Public class/attribute knowledge, including the existing column order."""
    return {'task': 'cub200', 'rule': rule, 'floor': floor,
            'class_names': list(db.class_names), 'percentages': db.attr.detach().cpu().tolist(),
            'dtype': str(db.attr.dtype).removeprefix('torch.'),
            'categories': [{'name': name, 'values': list(values), 'columns': list(columns)}
                           for name, values, columns in zip(db.categories, db.values, db.members)]}


def clutrr_schema(root=None):
    """Read only CLUTRR's published relation/rule YAML, never its example files."""
    import yaml
    from embedded_programs.clutrr.algebra import (
        ABSTRACT_RELATIONS, EDGE_RELATIONS, GENDERS, INVALID, RESULT_RELATIONS, STATED_RELATIONS,
    )
    from embedded_programs.clutrr.data import DATA_ROOT

    root = Path(root) if root is not None else DATA_ROOT
    relations = yaml.safe_load((root / 'relations_store.yaml').read_text())
    rules = yaml.safe_load((root / 'rules_store.yaml').read_text())
    inverse = dict(rules['symmetric']['family'])
    paired = rules['inverse-equivalence']['family']
    inverse.update(paired)
    inverse.update({v: k for k, v in paired.items()})
    return {'task': 'clutrr', 'relations': list(RESULT_RELATIONS), 'edge_relations': list(EDGE_RELATIONS),
            'stated_relations': list(STATED_RELATIONS), 'genders': list(GENDERS), 'invalid': INVALID,
            'names': {a: {g: relations[a][g]['rel'].replace('neice', 'niece') for g in GENDERS}
                      for a in sorted(ABSTRACT_RELATIONS)},
            'inverse': inverse, 'rules': rules['compositional']['family']}


def superclevr_schema(skeletons, *, space=None, part_space=None):
    """Postfix typed functions with free adapter slots, plus public object/part domains.

    Skeleton order is preserved: it is the learned program head's output basis.
    These are syntax declarations, never programs extracted from evaluation rows.
    """
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE
    from embedded_programs.superclevr.program.part_belief import default_part_space

    space = space or DEFAULT_SPACE
    part_space = part_space or default_part_space(space)
    return {'task': 'superclevr', 'skeletons': list(skeletons),
            'attributes': {a: list(v) for a, v in space.attributes},
            'parts': {'names': list(part_space.names),
                      'universe': {s: [part_space.names[i] for i in ids] for s, ids in part_space.universe},
                      'attributes': {a: list(v) for a, v in part_space.attributes}}}


def scene_spaces(schema):
    """Restore named bases without consulting datasets or question annotations."""
    from embedded_programs.superclevr.program.scene_belief import AttributeSpace
    from embedded_programs.superclevr.program.part_belief import PartSpace

    space = AttributeSpace.of(schema['attributes'])
    parts = schema['parts']
    names = tuple(parts['names'])
    universe = tuple((s, tuple(names.index(p) for p in members)) for s, members in parts['universe'].items())
    part_space = PartSpace(names, universe, tuple((a, tuple(v)) for a, v in parts['attributes'].items()))
    if tuple(s for s, _ in universe) != space.values('shape'):
        raise ValueError('part universe order must match the object shape domain')
    return space, part_space
