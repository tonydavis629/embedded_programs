"""Commit changes learned arguments before execution, with frozen reader weights."""
from types import SimpleNamespace
import torch
from torch import nn
from embedded_programs.result_tokens.tasks import ClutrrResult, CubResult


def test_clutrr_commit_executes_argmax_edges_not_argmax_answer():
    class Head(nn.Module):
        def forward(self, x):
            return SimpleNamespace(beliefs=x.softmax(-1))
    class Execute(nn.Module):
        def forward(self, edges, lengths):
            return edges[:, 0] * edges[:, 1]
    model = ClutrrResult(nn.Identity(), Head(), Execute(), max_edges=2)
    hidden = torch.tensor([[[2., 1.]], [[1., 2.]]])
    args = (hidden, torch.ones(2, 1, dtype=torch.long), torch.ones(2, 1, dtype=torch.bool))
    kw = dict(edge_groups=torch.tensor([0, 0]), edge_indices=torch.tensor([0, 1]), lengths=torch.tensor([2]))
    soft = model(*args, **kw)
    model.readout = 'commit'
    committed = model(*args, **kw)
    assert (soft > 0).all()
    assert torch.equal(committed, torch.zeros_like(committed))


def test_cub_commit_matches_published_reader_on_identical_states():
    from embedded_programs.cub.readout import CubReadout
    class Head(nn.Module):
        def posterior(self, hidden, mask, temperature):
            return hidden[:, 0].softmax(-1)
    class Tool(nn.Module):
        def commit(self, p):
            return torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).float()
        def forward(self, p):
            return p @ torch.tensor([[1., 0.], [0., 2.], [0., 2.]])
    reader = CubReadout(Head(), Tool(), torch.tensor(1.), temperature=1.)
    model = CubResult(reader, image_token_id=7, n_img=1)
    hidden = torch.tensor([[[1., .9, .9]]])
    ids, mask = torch.tensor([[7]]), torch.tensor([[True]])
    soft = model(hidden, ids, mask)
    model.readout = 'commit'
    commit = model(hidden, ids, mask)
    expected = reader(hidden.half().float(), mask, modes=('commit',))['commit']['probs']
    assert torch.equal(commit, expected)
    assert soft.argmax(-1).item() != commit.argmax(-1).item()


def test_empty_committed_kinship_result_has_no_program_answer():
    from scripts.eval.result_tokens.adherence import program_answer
    assert program_answer('clutrr', torch.zeros(3), ['a', 'b', 'c']) is None


def test_soft_cub_result_preserves_gradient_to_input_features():
    from embedded_programs.cub.readout import CubReadout
    class Head(nn.Module):
        def posterior(self, hidden, mask, temperature):
            return hidden[:, 0].softmax(-1)
    reader = CubReadout(Head(), nn.Identity(), torch.tensor(2.), temperature=1.)
    model = CubResult(reader, image_token_id=7, n_img=1)
    hidden = torch.tensor([[[1., .2, -.3]]], requires_grad=True)
    result = model(hidden, torch.tensor([[7]]), torch.tensor([[True]]))
    assert result.requires_grad
    result[0, 0].backward()
    assert hidden.grad.abs().sum() > 0
