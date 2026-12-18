"""Behaviour tests for the attribute read head: it must emit a real per-category distribution over
exactly that category's values, and the answer-only gradient must reach it through the compiled tool."""
from __future__ import annotations

import pytest
import torch

from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.reader import AttributeReadHead

pytestmark = pytest.mark.skipif(not load_bird_db.available(), reason="CUB-200-2011 attributes not present")

HID, T, B = 64, 20, 3


@pytest.fixture(scope="module")
def parts():
    tool = BirdIdentifier(load_bird_db())
    head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values, value_mask=tool.value_mask,
                             hidden=HID, dim=32, n_heads=4, n_layers=1)
    return tool, head


@pytest.fixture
def batch():
    torch.manual_seed(0)
    h = torch.randn(B, T, HID)
    m = torch.ones(B, T)
    m[1, 12:] = 0.0                                                     # a shorter image
    return h, m


def test_posterior_is_a_distribution_over_each_category(parts, batch):
    tool, head = parts
    p = head.posterior(*batch)
    assert p.shape == (B, tool.n_cats, tool.n_values)
    assert torch.allclose(p.sum(-1), torch.ones(B, tool.n_cats), atol=1e-5)
    assert (p >= 0).all()


def test_padded_value_slots_get_no_mass(parts, batch):
    """``bill_length`` has 3 values but the padded axis is 15 wide -- the softmax must not put mass on
    slots that do not name a real attribute, or the tool would score a phantom read."""
    tool, head = parts
    p = head.posterior(*batch)
    assert p[:, tool.value_mask == 0].abs().max() == 0.0


def test_masked_image_tokens_are_ignored(parts, batch):
    """Padding must not change the read: the same image with extra pad tokens reads identically."""
    tool, head = parts
    h, m = batch
    p = head.posterior(h, m)
    h2 = torch.cat([h, torch.randn(B, 5, HID) * 100], dim=1)
    m2 = torch.cat([m, torch.zeros(B, 5)], dim=1)
    assert torch.allclose(p, head.posterior(h2, m2), atol=1e-5)


def test_answer_only_loss_trains_the_head(parts, batch):
    """The whole premise: -log P(gold species) alone -- no attribute label -- must move the reader."""
    tool, head = parts
    h, m = batch
    y = torch.tensor([5, 100, 42])
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        loss = torch.nn.functional.cross_entropy(tool(head.posterior(h, m)) * 0.5, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.05, f"answer-only loss did not descend: {losses[0]} -> {losses[-1]}"


def test_committing_kills_the_gradient_without_straight_through(parts, batch):
    """Why the deployed pipeline cannot be trained end-to-end: argmax has zero gradient, so the answer
    never reaches the reader. This is what deferring the commitment buys."""
    tool, head = parts
    h, m = batch
    p = head.posterior(h, m)
    assert p.requires_grad
    assert not tool(tool.commit(p)).requires_grad, "commit should sever the answer from the reader"

    # the straight-through commit the hard training arm uses restores it (forward is still the
    # committed read; only the backward pass pretends otherwise)
    hard = tool.commit(p)
    st = tool(hard + p - p.detach())
    assert torch.allclose(st, tool(hard))
    assert torch.autograd.grad(st[:, 0].sum(), head.query)[0].abs().max() > 0
