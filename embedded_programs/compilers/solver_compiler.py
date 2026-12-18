"""Schema -> fixed tensors -> the repository's canonical tensor executors.

This is a domain compiler, not a general Python or vanilla Transformer compiler.
It preserves the existing solvers' soft-input behavior, approximations, and adapter bases.
"""
from copy import deepcopy
from dataclasses import dataclass

import torch

from embedded_programs.compilers.finite import Domain, compile_function, compile_rules, tabulate
from embedded_programs.compilers.arithmetic_program import compile_arithmetic
from embedded_programs.compilers.dpll import compile_satbench
from embedded_programs.compilers.solver_schemas import scene_spaces


def compile_cub(schema):
    """Gather named categorical attributes and lower the declared additive score."""
    groups = schema['categories']
    attr = torch.tensor(schema['percentages'], dtype=getattr(torch, schema.get('dtype', 'float32')))
    Domain('class', tuple(schema['class_names']))
    Domain('category', tuple(g['name'] for g in groups))
    for group in groups:
        Domain(group['name'], tuple(group['values']))
        if len(group['values']) != len(group['columns']):
            raise ValueError('category values and columns must have the same length')
    columns = [i for g in groups for i in g['columns']]
    if attr.ndim != 2 or len(schema['class_names']) != len(attr) or sorted(columns) != list(range(attr.shape[1])):
        raise ValueError('class/attribute table must match a partition of its columns')
    k, v = len(groups), max(len(g['values']) for g in groups)
    weights = attr.new_zeros(len(attr), k, v)
    mask = attr.new_zeros(k, v)
    for i, group in enumerate(groups):
        n = len(group['values'])
        weights[:, i, :n] = attr[:, group['columns']]
        mask[i, :n] = 1
    rule = schema.get('rule', 'tool')
    if rule == 'loglik':
        weights = torch.log((weights / weights.sum(-1, keepdim=True).clamp(min=1e-9))
                            .clamp(min=schema.get('floor', 1e-3)))
    elif rule != 'tool':
        raise ValueError(f'unknown rule {rule!r}')
    return {'weights': weights * mask, 'value_mask': mask}


def relation_metadata(schema):
    """Resolve the readable abstract/gender vocabulary once, at construction."""
    names = schema['names']
    info = {name: (abstract, gender) for abstract, variants in names.items() for gender, name in variants.items()}
    if set(info) != set(schema['relations']) - {schema['invalid']}:
        raise ValueError('relation names do not match the declared output domain')
    inverse = {(name, gender): names[schema['inverse'][abstract]][gender]
               for name, (abstract, _) in info.items() for gender in schema['genders']}
    return info, inverse


def compile_clutrr(schema):
    """Expand sparse abstract rules; the right operand supplies the result gender."""
    result = Domain('relation', tuple(schema['relations']))
    edge = Domain('edge', tuple(schema['edge_relations']))
    stated = Domain('stated', tuple(schema['stated_relations']))
    gender = Domain('gender', tuple(schema['genders']))
    _, inverse = relation_metadata(schema)
    names = schema['names']
    rules = [((names[left][lg], names[right][rg]), names[target][rg])
             for left, rights in schema['rules'].items() for right, target in rights.items()
             for lg in gender.values for rg in gender.values]
    composition = compile_rules((result, result), result, rules, default=schema['invalid'])
    edge_map = compile_function((edge,), result, lambda name: name).kernel
    # Unrepresentable readings intentionally carry zero mass, not INVALID edge mass.
    sentence = tabulate((Domain('direction', (0, 1)), gender, stated, edge),
                       lambda d, g, s, e: e == (s if d == 0 else inverse[s, g]))
    return {'table': composition.indices, 'composition_kernel': composition.kernel,
            'edge_map': edge_map, 'sentence_table': sentence}


def scene_inventory(keys):
    """Type-check postfix syntax before assigning slots or constructing a plan."""
    from embedded_programs.superclevr.program.programs import FUNCTIONS
    from embedded_programs.superclevr.program.program_inventory import Inventory
    from embedded_programs.superclevr.program.belief_executor import plan_of

    if not keys or len(set(keys)) != len(keys):
        raise ValueError('skeletons must be nonempty and unique; order fixes the adapter basis')
    for key in keys:
        stack = []
        for function in key.split():
            if function not in FUNCTIONS or function.startswith('filter_'):
                raise ValueError(f'unsupported skeleton function {function!r}; filters use typed slots')
            spec = FUNCTIONS[function]
            arity = len(spec.inputs)
            if arity and (len(stack) < arity or tuple(stack[-arity:]) != spec.inputs):
                raise ValueError(f'ill-typed skeleton at {function!r}: {key}')
            if arity:
                del stack[-arity:]
            stack.append(spec.output)
        if len(stack) != 1:
            raise ValueError(f'skeleton must return exactly one result: {key}')
    try:
        inventory = Inventory(keys, [0] * len(keys))
        for key in keys:
            plan_of(key)
    except (AssertionError, KeyError, IndexError) as exc:
        raise ValueError(f'skeleton exceeds the existing executor grammar: {keys}') from exc
    return inventory


def compile_superclevr(schema):
    from embedded_programs.superclevr.program.program_inventory import slot_value_mask
    from embedded_programs.compilers.scene_tables import compile_parts, compile_vocabulary

    inventory = scene_inventory(schema['skeletons'])
    space, parts = scene_spaces(schema)
    return (compile_vocabulary(space, parts) | compile_parts(parts)
            | {'used': inventory.used, 'value_mask': slot_value_mask()})


@dataclass
class CompiledProgram:
    """Portable fixed tensors and their named bases; contains no source callable.

    ``build()`` attaches tensors to the existing solver implementation. The schema
    contains public knowledge only; learned adapters and checkpoints stay separate.
    """
    schema: dict
    tensors: dict[str, torch.Tensor]

    def build(self):
        task = self.schema['task']
        if task == 'gsm8k':
            from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
            return ArithmeticSolver.from_compiled(self.schema, self.tensors)
        if task == 'satbench':
            from embedded_programs.sat.program import DPLL
            return DPLL.from_compiled(self.schema, self.tensors)
        if task == 'cub200':
            from embedded_programs.cub.program import BirdIdentifier
            return BirdIdentifier.from_compiled(self.schema, self.tensors)
        if task == 'clutrr':
            from embedded_programs.clutrr.algebra import KinshipAlgebra
            from embedded_programs.clutrr.program import KinshipExecutor
            algebra = KinshipAlgebra.from_compiled(self.schema, self.tensors)
            return KinshipExecutor(algebra)
        if task == 'superclevr':
            from embedded_programs.superclevr.program.tables import SuperClevrProgram
            return SuperClevrProgram(self.schema, self.tensors)
        raise ValueError(f'unknown compiler target {task!r}')

    def save(self, path):
        """Tensor/primitive-only artifact, loadable using ``weights_only=True``."""
        torch.save({'schema': self.schema, 'tensors': self.tensors}, path)


def compile_program(schema: dict) -> CompiledProgram:
    """Compile an explicit readable schema without model weights or task examples."""
    schema = deepcopy(schema)
    compilers = {'cub200': compile_cub, 'clutrr': compile_clutrr, 'superclevr': compile_superclevr,
                 'gsm8k': compile_arithmetic, 'satbench': compile_satbench}
    if schema['task'] not in compilers:
        raise ValueError(f"unknown compiler target {schema['task']!r}")
    return CompiledProgram(schema, compilers[schema['task']](schema))


def load_program(path, *, map_location='cpu') -> CompiledProgram:
    saved = torch.load(path, map_location=map_location, weights_only=True)
    return CompiledProgram(saved['schema'], saved['tensors'])
