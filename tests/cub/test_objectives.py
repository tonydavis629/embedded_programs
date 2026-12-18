"""Behaviour tests for the two answer seams: the exact pathwise gradient through the differentiable
tool, and the GRPO estimator that commits the attributes and calls the tool as a black box."""
from __future__ import annotations

import pytest
import torch

from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.objectives import exact_loss, grpo_loss

pytestmark = pytest.mark.skipif(not load_bird_db.available(), reason="CUB-200-2011 attributes not present")


@pytest.fixture(scope="module")
def tool():
    return BirdIdentifier(load_bird_db())


def _logits(tool, B=4, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(B, tool.n_cats, tool.n_values, requires_grad=True)
    return x


def test_degenerate_group_contributes_no_policy_gradient(tool):
    """When every sampled profile earns the same reward there is nothing to prefer, so the
    group-relative advantage is zero and GRPO must produce no update. This is the cold-start regime:
    early in training every sample is wrong, so most groups are degenerate."""
    logits = _logits(tool)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    # an impossible target guarantees reward 0 for every sample -> zero variance in every group
    y = torch.full((4,), -1, dtype=torch.long)
    out = grpo_loss(p, tool, y, g=8, generator=torch.Generator().manual_seed(0), ent_coef=0.0)
    out["loss"].backward()
    assert out["reward"] == 0.0
    assert logits.grad.abs().max() == 0.0


def test_grpo_learns_when_some_samples_hit(tool):
    """With a reachable target the estimator must find it: reward climbs from near chance."""
    torch.manual_seed(0)
    logits = torch.zeros(2, tool.n_cats, tool.n_values, requires_grad=True)
    y = torch.tensor([7, 7])
    opt = torch.optim.Adam([logits], lr=0.2)
    gen = torch.Generator().manual_seed(0)
    first = last = None
    for step in range(120):
        p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
        out = grpo_loss(p, tool, y, g=32, generator=gen, ent_coef=0.0)
        opt.zero_grad(); out["loss"].backward(); opt.step()
        if step == 0:
            first = out["reward"]
        last = out["reward"]
    assert last > first, f"GRPO reward did not improve: {first} -> {last}"


def test_grpo_has_no_signal_at_cold_start_but_the_exact_seam_does(tool):
    """The crux of the comparison. From an untrained reader on the real 200-way problem, a committed
    profile almost never lands on the right species, so nearly every group earns one uniform reward,
    has zero advantage, and teaches REINFORCE nothing. The exact seam, reading the same posterior,
    has gradient on every image and every category because it never has to hit the answer."""
    y = torch.arange(0, 64, 4)                                          # 16 images, spread over classes

    logits = _logits(tool, B=16)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    out = grpo_loss(p, tool, y, g=32, generator=torch.Generator().manual_seed(0), ent_coef=0.0)
    out["loss"].backward()
    assert out["degenerate_frac"] > 0.7, f"expected a mostly dead estimator, got {out['degenerate_frac']}"
    live = (logits.grad.abs().sum(dim=(1, 2)) > 0).float().mean()
    assert live < 0.5, f"expected gradient on a minority of images, got {live}"

    logits = _logits(tool, B=16)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    exact_loss(p, tool, y, scale=torch.tensor(1.0))["loss"].backward()
    assert (logits.grad.abs().sum(dim=(1, 2)) > 0).all(), "exact seam should reach every image"
    assert (logits.grad.abs().sum(dim=(0, 2)) > 0).all(), "exact seam should reach every category"


def test_shaped_reward_restores_a_gradient_at_cold_start(tool):
    """The fairness control: if GRPO only fails because a binary reward is never hit, partial credit
    for the gold species' rank should give it something to climb. It does -- so the comparison is not
    just "we forgot to shape the reward"."""
    y = torch.tensor([3, 9, 100, 55])
    logits = _logits(tool)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    out = grpo_loss(p, tool, y, g=32, generator=torch.Generator().manual_seed(0), ent_coef=0.0,
                    shaped=True)
    out["loss"].backward()
    assert logits.grad.abs().max() > 0

    draws = [grpo_loss(p, tool, y, g=8, generator=torch.Generator().manual_seed(s),
                       ent_coef=0.0, shaped=True)["loss"].item() for s in range(6)]
    assert len(set(draws)) > 1, "the sampled estimator should vary across seeds"


def test_exact_loss_is_deterministic(tool):
    """No sampling in the exact seam: same input, same loss, no estimator variance."""
    logits = _logits(tool)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    y = torch.tensor([3, 9, 100, 55])
    a = exact_loss(p, tool, y, scale=torch.tensor(1.0))["loss"]
    b = exact_loss(p, tool, y, scale=torch.tensor(1.0))["loss"]
    assert torch.equal(a, b)


def test_grpo_reward_counts_committed_tool_calls(tool):
    """GRPO's cost is G tool calls per image; the exact seam needs one. Reporting it keeps the
    compute comparison honest."""
    logits = _logits(tool, B=5)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    out = grpo_loss(p, tool, torch.zeros(5, dtype=torch.long), g=16,
                    generator=torch.Generator().manual_seed(0))
    assert out["n_calls"] == 5 * 16
    assert exact_loss(p, tool, torch.zeros(5, dtype=torch.long),
                      scale=torch.tensor(1.0))["n_calls"] == 5
