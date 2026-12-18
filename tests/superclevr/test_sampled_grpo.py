"""Adapter GRPO on Super-CLEVR: complete argument sets drawn from the same beliefs SPACE executes
exactly, run through the discrete executor, and credited by a group-centred policy gradient."""
import torch

from embedded_programs.superclevr.program.belief_executor import execute_belief
from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import Inventory, N_SLOTS, V_MAX, skeleton_key, slot_value_mask
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief, one_hot_scene
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX
from embedded_programs.superclevr.reader.reader import ProgramBelief
from embedded_programs.superclevr.reader.sampled import grpo_loss, sample_arguments, sampled_answers

PARTS = default_part_space(DEFAULT_SPACE)
SCENE = {
    "objects": [
        {"color": "red", "material": "metal", "size": "large", "shape": "sedan",
         "parts": {"hood": {"color": "blue", "material": "metal", "size": "large"},
                   "roof": {"color": "green", "material": "rubber", "size": "large"}}},
        {"color": "blue", "material": "rubber", "size": "small", "shape": "sedan", "parts": {}},
        {"color": "red", "material": "rubber", "size": "small", "shape": "truck", "parts": {}},
    ],
    "relationships": {"behind": [[1], [], [0, 1]], "front": [[2], [0, 2], []],
                      "left": [[1, 2], [2], []], "right": [[], [0], [0, 1]]},
}
PROGRAMS = [
    ["scene", "filter_color=red", "count"],
    ["scene", "filter_color=blue", "unique", "query_shape"],
    ["scene", "filter_material=metal", "unique", "relate=left", "filter_color=red", "exist"],
    ["scene", "filter_color=blue", "unique", "relate=right", "count"],
    ["scene", "filter_material=metal", "unique", "part_of=hood", "query_pcolor"],
]


def _point_program(tokens_list):
    """A one-hot program belief per question over an inventory holding exactly these programs."""
    programs = [parse(t) for t in tokens_list]
    keys = list(dict.fromkeys(skeleton_key(p) for p in programs))
    inventory = Inventory(keys, [1] * len(keys))
    encoded = [inventory.encode(p) for p in programs]
    skel = torch.full((len(programs), len(keys)), -1e4)
    slots = torch.full((len(programs), N_SLOTS, V_MAX), -1e4)
    for b, (s, values) in enumerate(encoded):
        skel[b, s] = 0
        slots[b, torch.arange(N_SLOTS), torch.tensor(values)] = 0
    slots = slots.masked_fill(~slot_value_mask(), float("-inf"))
    return programs, inventory, ProgramBelief(skel.log_softmax(-1), slots.log_softmax(-1))


def test_samples_at_one_hot_beliefs_reproduce_the_discrete_executor():
    programs, inventory, belief = _point_program(PROGRAMS)
    one = one_hot_scene(SCENE, 4, part_space=PARTS)
    B = len(programs)
    scene = SceneBelief(*(x.expand(B, *x.shape[1:]) for x in one))
    draw = sample_arguments(scene, belief, inventory.used, 6, generator=torch.Generator().manual_seed(0))
    answers = sampled_answers(inventory, draw, PARTS)
    expected = torch.tensor([ANSWER_INDEX[execute(p, SCENE)] for p in programs])
    assert (answers == expected[:, None]).all()
    assert torch.isfinite(draw.logp).all() and draw.logp.abs().max() < 1e-3


def test_sampled_answer_frequencies_match_the_exact_belief_executor():
    programs, inventory, belief = _point_program([PROGRAMS[2]])
    gen = torch.Generator().manual_seed(1)
    K, C = 3, DEFAULT_SPACE.n_combos
    one = one_hot_scene(SCENE, K, part_space=PARTS)
    # soften the true scene: a little mass on random states, relations and part states
    state = 0.7 * one.state() + 0.3 * torch.rand(1, K, C + 1, generator=gen).softmax(-1)
    rel = 0.6 * one.rel + 0.4 * torch.rand(*one.rel.shape, generator=gen)
    parts = 0.8 * one.parts + 0.2 * torch.rand(*one.parts.shape, generator=gen).softmax(-1)
    presence = 1 - state[..., -1]
    scene = SceneBelief(presence, state[..., :-1] / presence[..., None], rel, parts)
    exact = execute_belief(inventory.skeletons[0], torch.tensor([inventory.encode(programs[0])[1]]),
                           scene.state(), rel, DEFAULT_SPACE, parts, PARTS)
    draw = sample_arguments(scene, belief, inventory.used, 6000, generator=gen)
    answers = sampled_answers(inventory, draw, PARTS)[0]
    for index in (ANSWER_INDEX["yes"], ANSWER_INDEX["no"]):
        assert abs((answers == index).float().mean() - exact.mass[0, index]) < 0.025
    assert abs((answers < 0).float().mean() - exact.invalid[0]) < 0.025


def test_grpo_gradient_is_nonzero_only_when_group_rewards_differ():
    _, inventory, _ = _point_program(PROGRAMS[:2])
    skel = torch.zeros(1, len(inventory.keys), requires_grad=True)
    slots = torch.zeros(1, N_SLOTS, V_MAX).masked_fill(~slot_value_mask(), float("-inf")).requires_grad_(True)
    part_logits = torch.zeros(1, 3, len(PARTS.names), PARTS.n_states, requires_grad=True)
    one = one_hot_scene(SCENE, 3, part_space=PARTS)
    scene = SceneBelief(one.presence, one.attrs, one.rel, part_logits.softmax(-1))
    program = ProgramBelief(skel.log_softmax(-1), slots.log_softmax(-1))
    draw = sample_arguments(scene, program, inventory.used, 8, generator=torch.Generator().manual_seed(2))
    mixed = torch.tensor([[1., 0, 0, 1, 0, 0, 0, 0]])
    grads = torch.autograd.grad(grpo_loss(draw.logp, mixed), (skel, slots, part_logits), retain_graph=True)
    assert all(g.abs().sum() > 0 for g in grads)
    flat = torch.autograd.grad(grpo_loss(draw.logp, torch.ones(1, 8)), (skel, part_logits))
    assert all(g.abs().sum() == 0 for g in flat)


def test_illegal_programs_get_no_answer():
    # ``unique`` on the two red objects is an illegal step: the sample gets answer -1, never reward
    programs, inventory, belief = _point_program([["scene", "filter_color=red", "unique", "query_shape"]])
    draw = sample_arguments(one_hot_scene(SCENE, 3, part_space=PARTS), belief, inventory.used, 2,
                            generator=torch.Generator().manual_seed(3))
    assert (sampled_answers(inventory, draw, PARTS) == -1).all()
