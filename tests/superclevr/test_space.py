"""Answer gradients must train fresh program and part readers through one public forward."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from embedded_programs.superclevr.space import SuperClevrSpaceModel
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import Inventory, N_SLOTS, V_MAX, key_slot, slot_value_mask
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX
from embedded_programs.superclevr.data.parts import PART_KEYS
from embedded_programs.superclevr.reader.part_head import PartReadHead


def test_program_auxiliary_loss_changes_program_gradients_only():
    from embedded_programs.superclevr.space import training_loss
    from embedded_programs.superclevr.reader.reader import ProgramBelief
    inventory = Inventory(['scene count', 'scene exist'], [0, 0])
    skeleton = torch.tensor([[.2, -.2]], requires_grad=True)
    slots = torch.zeros(1, N_SLOTS, V_MAX, requires_grad=True)
    # Independent part logits represent the answer path; program labels must not
    # provide any additional derivative to this path.
    parts = torch.zeros(1, len(ANSWER_INDEX), requires_grad=True)
    output = {'mixture': SimpleNamespace(mass=parts.softmax(-1)),
              'program': ProgramBelief(skeleton.log_softmax(-1), slots.log_softmax(-1))}
    labels = [{'answer': '1', 'program': ['scene', 'exist']}]
    answer_loss = training_loss(output, labels, inventory, program_weight=0.)
    supervised_loss = training_loss(output, labels, inventory, program_weight=1.)
    answer_gradient = torch.autograd.grad(answer_loss, parts, retain_graph=True)[0]
    part_gradient, program_gradient = torch.autograd.grad(supervised_loss, (parts, skeleton))
    torch.testing.assert_close(answer_gradient, part_gradient)
    assert program_gradient.abs().sum() > 0
    assert supervised_loss > answer_loss


def test_answer_only_training_does_not_read_program_labels():
    from embedded_programs.superclevr.space import training_loss
    class AnswerOnly(dict):
        def __getitem__(self, key):
            assert key == 'answer'
            return super().__getitem__(key)
    mass = torch.ones(1, len(ANSWER_INDEX)) / len(ANSWER_INDEX)
    loss = training_loss({'mixture': SimpleNamespace(mass=mass)},
                         [AnswerOnly(answer='1')], None, program_weight=0.)
    torch.testing.assert_close(loss, -mass[0, ANSWER_INDEX['1']].log())


class TinyTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8)])

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.layers[0](self.embedding(input_ids)))


class TinyProgramHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.skeleton = nn.Linear(8, 2)
        logits = torch.full((N_SLOTS, V_MAX), -20.)
        logits[:, 0] = 20.
        logits[key_slot(0), 0] = -20.
        logits[key_slot(0), PART_KEYS.index('hood')] = 20.
        self.slots = nn.Parameter(logits)

    def forward(self, hidden, mask, input_ids=None):
        return self.skeleton(hidden.mean(1)), self.slots.masked_fill(~slot_value_mask(), -torch.inf)[None].expand(len(hidden), -1, -1)


@pytest.mark.parametrize('factorized', [False, True])
def test_joint_answer_path_trains_both_readers_and_text_features(factorized):
    torch.manual_seed(3)
    inventory = Inventory(['scene count', 'scene unique part_of query_pcolor'], [0, 0])
    ps = default_part_space(DEFAULT_SPACE)
    part_head = PartReadHead(ps, hidden=8, dim=8, n_heads=2, n_layers=1, factorized=factorized)
    model = SuperClevrSpaceModel(TinyTrunk(), TinyProgramHead(), part_head, inventory, ps,
                               {'top_k': 2, 'cover': 2, 'cover_min': 0., 'explore': 0, 'sample_args': 0})
    attrs = torch.zeros(1, 1, DEFAULT_SPACE.n_combos)
    attrs[0, 0, DEFAULT_SPACE.combo_index({'color': 'red', 'size': 'small', 'material': 'metal', 'shape': 'sedan'})] = 1.
    inputs = {'input_ids': torch.tensor([[1, 2, 3]]), 'attention_mask': torch.ones(1, 3),
        'scene': SceneBelief(torch.ones(1, 1), attrs, torch.zeros(1, 1, 1, 4)),
        'crops': torch.randn(1, 4, 8), 'positions': torch.rand(1, 4, 2), 'crop_mask': torch.ones(1, 4),
        'shapes': torch.tensor([DEFAULT_SPACE.values('shape').index('sedan')]),
        'image_rows': torch.tensor([0]), 'object_slots': torch.tensor([0])}
    output = model(**inputs)
    loss = -output['mixture'].mass[0, ANSWER_INDEX['blue']].log()
    loss.backward()
    for component in (model.trunk, model.program_head, model.part_head):
        assert sum(p.grad.abs().sum() for p in component.parameters() if p.grad is not None) > 0
    model.eval()
    with torch.no_grad():
        commit = model.commit(output)
    assert torch.isclose(commit.mass.sum(), torch.tensor(1.))
    assert (commit.mass > .5).sum() == 1
