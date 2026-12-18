"""Compiler equivalence uses public schemas and synthetic beliefs, never task labels."""
import json
from pathlib import Path

import pytest
import torch

from embedded_programs.compilers import (
    compile_program, cub_schema, load_program, superclevr_schema,
)
from embedded_programs.compilers.finite import Domain, compile_function, compile_rules
from embedded_programs.cub.program import BirdDB, BirdIdentifier
from embedded_programs.superclevr.program.belief_executor import execute_programs
from embedded_programs.superclevr.program.part_belief import PartSpace
from embedded_programs.superclevr.program.program_inventory import Inventory, N_SLOTS, SLOT_SIZES, skeleton_key
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import AttributeSpace, SceneBelief


SPACE = AttributeSpace.of({'color': ('red', 'blue'), 'material': ('rubber',),
                           'size': ('small',), 'shape': ('sedan', 'jet')})
PARTS = PartSpace.build(('sedan', 'jet'), [(a, SPACE.values(a)) for a in ('color', 'material', 'size')],
                       {'sedan': ('hood', 'roof'), 'jet': ('fin', 'roof')})
PROGRAMS = [
    'scene filter_color=red count',
    'scene exist',
    'scene filter_shape=car unique query_color',
    'scene filter_color=red unique relate=left count',
    'scene filter_color=red unique same_shape count',
    'scene filter_color=red scene filter_shape=jet union count',
    'scene filter_color=red scene filter_shape=jet intersect count',
    'scene filter_color=red count scene filter_shape=jet count less_than',
    'scene filter_color=red count scene filter_shape=jet count greater_than',
    'scene filter_color=red count scene filter_shape=jet count equal_integer',
    'scene filter_color=red unique query_size scene filter_shape=jet unique query_size equal_size',
    'scene filter_shape=sedan unique part_of=hood query_pcolor',
    'scene parts_role=part filter_pcolor=red owners count',
    'scene parts_role=roof filter_pcolor=blue owners exist',
    'scene parts_role=roof filter_pcolor=red owners count scene parts_role=part filter_pcolor=blue owners count less_than',
    'scene filter_shape=sedan unique part_of=hood query_pcolor scene filter_color=red unique part_of=roof query_pcolor equal_color',
    'scene filter_shape=sedan unique part_of=hood query_pcolor scene filter_color=red unique part_of=hood query_pcolor equal_color',
    'scene unique relate=left unique relate=right unique relate=left count',
]


def synthetic_db():
    return BirdDB(torch.tensor([[0., 25., 75., 90., 10.], [60., 20., 20., 15., 85.]]),
                  ['color', 'shape'], [['red', 'green', 'blue'], ['round', 'long']],
                  [[0, 1, 2], [3, 4]], ['bird_a', 'bird_b'])


def test_function_and_sparse_rules_lower_to_the_same_categorical_kernel():
    bits = Domain('bit', (0, 1))
    fn = compile_function((bits, bits), bits, lambda a, b: a ^ b)
    rules = compile_rules((bits, bits), bits, [((0, 1), 1), ((1, 0), 1)], default=0)
    assert torch.equal(fn.indices, torch.tensor([[0, 1], [1, 0]]))
    assert torch.equal(fn.kernel, rules.kernel)
    # Independent soft inputs are pushed forward by the same fixed one-hot map.
    joint = torch.tensor([.75, .25])[:, None] * torch.tensor([.6, .4])[None]
    torch.testing.assert_close(joint.flatten() @ fn.kernel, torch.tensor([.55, .45]))
    with pytest.raises(ValueError, match='conflict'):
        compile_rules((bits,), bits, [((0,), 0), ((0,), 1)], default=0)
    with pytest.raises(ValueError, match='domain'):
        compile_function((bits,), bits, lambda a: 2)


@pytest.mark.parametrize('rule', ['tool', 'loglik'])
def test_cub_tensors_outputs_gradients_and_saved_usage(rule, tmp_path):
    db = synthetic_db()
    artifact = compile_program(cub_schema(db, rule=rule))
    path = tmp_path / 'cub.pt'
    artifact.save(path)
    model = load_program(path).build()
    reference = BirdIdentifier(db, rule)
    assert set(model.state_dict()) == set(reference.state_dict())
    assert not list(model.parameters())
    for hard in (False, True):
        p = torch.tensor([[[.2, .3, .5], [.7, .3, 0.]], [[1., 0., 0.], [0., 1., 0.]]],
                         dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[1., 1.], [1., 0.]], dtype=torch.float64)
        if hard:
            p = model.commit(p).requires_grad_()
        actual, expected = model(p, mask), reference(p, mask)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        ga = torch.autograd.grad(actual.square().sum(), p, retain_graph=True)[0]
        gb = torch.autograd.grad(expected.square().sum(), p)[0]
        torch.testing.assert_close(ga, gb, atol=0, rtol=0)
        assert ga.abs().sum() > 0


def test_all_current_public_grammar_skeletons_keep_order_and_execute():
    grammar = json.loads((Path(__file__).parent / 'fixtures/public_superclevr_skeletons.json').read_text())
    model = compile_program(superclevr_schema(grammar['skeletons'])).build()
    assert model.inventory.keys == grammar['skeletons']
    b, c = len(grammar['skeletons']), model.space.n_combos
    generator = torch.Generator().manual_seed(193)
    state = torch.rand(b, 2, c + 1, generator=generator, dtype=torch.float64)
    state /= state.sum(-1, keepdim=True)
    parts = torch.rand(b, 2, len(model.part_space.names), model.part_space.n_states,
                       generator=generator, dtype=torch.float64)
    parts /= parts.sum(-1, keepdim=True)
    rel = torch.rand(b, 2, 2, 4, generator=generator, dtype=torch.float64)
    ids = torch.arange(b - 1, -1, -1)  # preserve row order through mixed-skeleton dispatch
    slots = torch.stack([torch.randint(n, (b,), generator=generator) for n in SLOT_SIZES], 1)
    expected = execute_programs(model.inventory.skeletons, ids, slots, state, rel,
                                parts=parts, part_space=model.part_space)
    actual = model(ids, slots, state, rel, parts, chunk=1)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_compiled_scene_is_a_drop_in_for_adapter_program_mixtures():
    from embedded_programs.superclevr.reader.reader import ProgramBelief, mixture_law

    model = compile_program(superclevr_schema(['scene count', 'scene exist'], space=SPACE, part_space=PARTS)).build()
    skeleton_logits = torch.tensor([[.7, -.2]], requires_grad=True)
    slot_logits = -torch.linspace(0, 2, model.value_mask.shape[-1]).repeat(1, N_SLOTS, 1)
    slot_logits.requires_grad_()  # favor 'any', so selected candidates depend on scene presence
    law = ProgramBelief(skeleton_logits.log_softmax(-1),
                        slot_logits.masked_fill(~model.value_mask, -torch.inf).log_softmax(-1))
    presence = torch.tensor([[.8, .4]], requires_grad=True)
    attrs = torch.full((1, 2, SPACE.n_combos), 1 / SPACE.n_combos)
    scene = SceneBelief(presence, attrs, torch.zeros(1, 2, 2, 4))
    expected = mixture_law(model.inventory, scene, law, k=3, cover=2, space=SPACE)
    actual = mixture_law(model.inventory, scene, law, k=3, cover=2, space=SPACE, executor=model.execute)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    inputs = (skeleton_logits, slot_logits, presence)
    ga = torch.autograd.grad(actual.mass.square().sum(), inputs, retain_graph=True)
    gb = torch.autograd.grad(expected.mass.square().sum(), inputs)
    for got, want in zip(ga, gb):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
        assert got.abs().sum() > 0


@pytest.mark.parametrize('hard', [False, True])
def test_superclevr_object_relation_and_part_programs_match_existing_usage(hard, tmp_path, monkeypatch):
    programs = [parse(p.split()) for p in PROGRAMS]
    inventory = Inventory(list(dict.fromkeys(skeleton_key(p) for p in programs)), [0] * len(set(map(skeleton_key, programs))))
    encoded = [inventory.encode(p) for p in programs]
    ids, slots = torch.tensor([s for s, _ in encoded]), torch.tensor([v for _, v in encoded])
    artifact = compile_program(superclevr_schema(inventory.keys, space=SPACE, part_space=PARTS))
    path = tmp_path / 'scene.pt'
    artifact.save(path)
    model = load_program(path).build()
    assert torch.equal(model.used, inventory.used)
    assert not list(model.parameters())
    generator = torch.Generator().manual_seed(174)
    b = len(programs)
    state = torch.rand(b, 2, SPACE.n_combos + 1, generator=generator, dtype=torch.float64)
    parts = torch.rand(b, 2, len(PARTS.names), PARTS.n_states, generator=generator, dtype=torch.float64)
    rel = torch.rand(b, 2, 2, 4, generator=generator, dtype=torch.float64)
    if hard:
        state = torch.nn.functional.one_hot(state.argmax(-1), state.shape[-1]).double()
        parts = torch.nn.functional.one_hot(parts.argmax(-1), parts.shape[-1]).double()
        rel = (rel > .5).double()
    else:
        state = state / state.sum(-1, keepdim=True)
        parts = parts / parts.sum(-1, keepdim=True)
    state, parts, rel = (x.requires_grad_() for x in (state, parts, rel))
    expected = execute_programs(inventory.skeletons, ids, slots, state, rel, SPACE, parts=parts, part_space=PARTS)
    # Neither the source DSL nor a schema/function compiler may run inside forward.
    with monkeypatch.context() as m:
        import embedded_programs.superclevr.program.belief_executor as executor
        m.setattr(executor, 'plan_of', lambda *a: pytest.fail('runtime program compilation'))
        m.setattr(Inventory, 'materialize', lambda *a: pytest.fail('runtime program interpretation'))
        actual = model(ids, slots, state, rel, parts)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    ga = torch.autograd.grad(actual.mass.square().sum(), (state, rel, parts), retain_graph=True)
    gb = torch.autograd.grad(expected.mass.square().sum(), (state, rel, parts))
    for got, want in zip(ga, gb):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    if not hard:
        assert all(g.abs().sum() > 0 for g in ga)


@pytest.mark.parametrize('key', ['scene query_color', 'scene count count', 'count', 'scene unique', 'scene typo count'])
def test_ill_typed_or_unsupported_scene_program_is_rejected_at_compile_time(key):
    with pytest.raises(ValueError):
        compile_program(superclevr_schema([key]))


def sat_registers():
    """Empty CNF, empty clause, forced SAT, contradiction, branching SAT/UNSAT."""
    clauses = torch.tensor([
        [[0, 0], [0, 0], [0, 0], [0, 0]],
        [[0, 0], [0, 0], [0, 0], [0, 0]],
        [[1, 0], [-1, 2], [0, 0], [0, 0]],
        [[1, 0], [-1, 0], [0, 0], [0, 0]],
        [[1, 2], [-1, 2], [1, -2], [0, 0]],
        [[1, 2], [-1, 2], [1, -2], [-1, -2]],
    ])
    return {'clauses': clauses, 'n_vars': torch.tensor([2, 2, 2, 1, 2, 2]),
            'n_clauses': torch.tensor([0, 1, 2, 2, 3, 4])}


def test_satbench_is_a_drop_in_for_the_weighted_formula_interface():
    from embedded_programs.compilers import satbench_schema
    from embedded_programs.sat.program import DPLL
    from embedded_programs.sat.reader.verdict_marginal import verdict_marginal

    spec = dict(n_max=3, m_max=4, k_max=2, d_max=3, max_steps=7)
    compiled, reference = compile_program(satbench_schema(**spec)).build(), DPLL(**spec)
    cnfs = {k: v[2:4] for k, v in sat_registers().items()}
    logits = torch.tensor([.4, -.3], requires_grad=True)
    logps = logits.log_softmax(0)
    got, expected = verdict_marginal(cnfs, logps, compiled), verdict_marginal(cnfs, logps, reference)
    for a, b in zip(got, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    ga = torch.autograd.grad(got[0], logits, retain_graph=True)[0]
    gb = torch.autograd.grad(expected[0], logits)[0]
    torch.testing.assert_close(ga, gb, atol=0, rtol=0)
    assert ga.abs().sum() > 0


def test_register_schema_rejects_unsupported_operations_and_invalid_bounds():
    from embedded_programs.compilers import gsm8k_schema, satbench_schema

    arithmetic = gsm8k_schema()
    arithmetic['operations'][0] = 'power'
    for schema in (arithmetic, gsm8k_schema(top_k=0), satbench_schema(d_max=0)):
        with pytest.raises(ValueError):
            compile_program(schema)
