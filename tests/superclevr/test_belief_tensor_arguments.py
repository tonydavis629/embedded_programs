"""Predicted argument values must remain tensors through scene execution."""
import pytest
import torch

from embedded_programs.superclevr.program.belief_executor import execute_belief
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import Inventory, skeleton_key
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE


@pytest.mark.parametrize('tokens', [
    ['scene', 'filter_color=red', 'count'],
    ['scene', 'filter_shape=car', 'unique', 'query_size'],
    ['scene', 'filter_shape=sedan', 'unique', 'part_of=hood', 'query_pcolor'],
    ['scene', 'parts_role=part', 'filter_pcolor=red', 'owners', 'count'],
])
def test_execution_does_not_parse_predicted_arguments_on_cpu(tokens, monkeypatch):
    program = parse(tokens)
    inventory = Inventory([skeleton_key(program)], [0])
    _, slots = inventory.encode(program)
    slots = torch.tensor([slots, slots])
    torch.manual_seed(13)
    state = torch.rand(2, 2, DEFAULT_SPACE.n_combos + 1, dtype=torch.float64)
    state /= state.sum(-1, keepdim=True)
    part_space = default_part_space(DEFAULT_SPACE)
    parts = torch.rand(2, 2, len(part_space.names), part_space.n_states, dtype=torch.float64)
    parts /= parts.sum(-1, keepdim=True)
    parts.requires_grad_()
    rel = torch.zeros(2, 2, 2, 4, dtype=torch.float64)
    expected = execute_belief(inventory.skeletons[0], slots, state, rel, parts=parts, part_space=part_space)
    def forbidden(*args, **kwargs):
        raise AssertionError('predicted arguments copied to a Python/CPU interpreter')
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, 'tolist', forbidden)
        m.setattr(torch.Tensor, 'cpu', forbidden)
        result = execute_belief(inventory.skeletons[0], slots, state, rel, parts=parts, part_space=part_space)
        assert torch.allclose(result.mass, expected.mass, atol=1e-12)
        if 'part_of=hood' in tokens or 'parts_role=part' in tokens:
            result.mass.square().sum().backward()
            assert parts.grad is not None and parts.grad.abs().sum() > 0
