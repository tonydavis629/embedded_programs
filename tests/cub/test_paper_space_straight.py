"""The E4B straight-through seam trains from a committed forward pass."""

import torch

from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.reader import AttributeReadHead
from scripts.controls.cub_frozen_reader import train_epoch
from tests.resources import needs_cub


@needs_cub
def test_straight_training_updates_differ_from_soft_and_keep_gradient():
    tool = BirdIdentifier(load_bird_db(), rule="loglik")
    hidden = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(5))
    mask = torch.ones(2, 4)
    labels = torch.tensor([0, 1])
    updates = []
    for seam in ("soft", "straight"):
        torch.manual_seed(0)
        head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values,
                                 value_mask=tool.value_mask, hidden=16, dim=16,
                                 n_layers=0)
        before = head.query.detach().clone()
        scale = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([*head.parameters(), scale], lr=0.001)
        cfg = {"batch_size": 2, "device": "cpu", "temperature": 1.0,
               "commit_in_training": seam}
        summary = train_epoch(head, tool, scale, optimizer, None, hidden, mask,
                              labels, cfg)
        assert summary["presentations"] == 2
        assert not torch.equal(head.query.detach(), before)
        updates.append(head.query.detach().clone())
    assert not torch.equal(updates[0], updates[1])


@needs_cub
def test_shaped_grpo_trains_committed_reader_on_cached_features():
    tool = BirdIdentifier(load_bird_db(), rule="tool")
    hidden = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(7))
    mask = torch.ones(2, 4)
    labels = torch.tensor([0, 1])
    torch.manual_seed(0)
    head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values,
                             value_mask=tool.value_mask, hidden=16, dim=16,
                             n_layers=0)
    before = head.query.detach().clone()
    scale = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([*head.parameters(), scale], lr=0.001)
    cfg = {"batch_size": 2, "device": "cpu", "temperature": 1.0,
           "commit_in_training": "soft", "objective": "grpo", "grpo_g": 4,
           "ent_coef": 0.01, "shaped_reward": True}
    summary = train_epoch(head, tool, scale, optimizer, None, hidden, mask,
                          labels, cfg)
    assert summary["presentations"] == 2
    assert 0 <= summary["reward"] <= 1
    assert 0 <= summary["degenerate_fraction"] <= 1
    assert not torch.equal(head.query.detach(), before)
