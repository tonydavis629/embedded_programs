"""Score-function advantages whose baselines are predictable from other rollouts."""
from __future__ import annotations

import torch


def predictable_advantages(reward: torch.Tensor, *, baseline: str) -> torch.Tensor:
    """Return advantages for iid rollout groups in the last dimension.

    ``complement_loo`` uses ``1 - mean(R_-i)``.  The baseline never observes the
    current action, so multiplying the result by its score keeps REINFORCE unbiased.
    Unlike reward centering, it is nonzero on all-failure and all-success groups.
    For a Bernoulli success-mass parameter it estimates the zero-variance baseline
    ``1 - p`` rather than the conventional, variance-poor ``p``.
    """
    if baseline == "mean_center":
        return reward - reward.mean(dim=-1, keepdim=True)
    if baseline == "mean_std":
        # Standard GRPO: centre and divide by the group's reward spread.
        centered = reward - reward.mean(dim=-1, keepdim=True)
        return centered / (reward.std(dim=-1, keepdim=True) + 1e-4)
    if baseline != "complement_loo":
        raise ValueError(f"unknown score-function baseline: {baseline}")
    group = reward.shape[-1]
    if group < 2:
        raise ValueError("complement_loo requires at least two rollouts")
    other_mean = (reward.sum(dim=-1, keepdim=True) - reward) / (group - 1)
    return reward - (1.0 - other_mean)


__all__ = ["predictable_advantages"]
