"""Behavioral checks for predictable score-function baselines."""
import itertools

import torch

from embedded_programs.core.policy_gradient import predictable_advantages


def test_complement_baseline_learns_from_homogeneous_groups():
    rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    advantage = predictable_advantages(rewards, baseline="complement_loo")
    assert torch.equal(advantage[0], -torch.ones(4))
    assert torch.equal(advantage[1], torch.ones(4))


def test_complement_baseline_is_unbiased_for_bernoulli_success_mass():
    """Exhaust all rollout groups and recover d sigmoid(theta) / d theta exactly."""
    p, group = 0.17, 4
    estimate = 0.0
    for outcomes in itertools.product((0.0, 1.0), repeat=group):
        reward = torch.tensor([outcomes])
        advantage = predictable_advantages(reward, baseline="complement_loo")[0]
        score = reward[0] - p  # derivative of Bernoulli log-probability wrt its logit
        probability = p ** sum(outcomes) * (1 - p) ** (group - sum(outcomes))
        estimate += probability * float((advantage * score).mean())
    assert abs(estimate - p * (1 - p)) < 1e-7


def test_current_reward_does_not_enter_its_own_predictable_baseline():
    a = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    b = a.clone()
    b[0, 1] = 1.0
    adv_a = predictable_advantages(a, baseline="complement_loo")
    adv_b = predictable_advantages(b, baseline="complement_loo")
    # Changing rollout 1 changes its advantage only through R_1, by exactly one.
    assert adv_b[0, 1] - adv_a[0, 1] == 1


def test_mean_center_remains_available_as_the_control():
    rewards = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    got = predictable_advantages(rewards, baseline="mean_center")
    assert torch.equal(got, torch.tensor([[-0.5, 0.5, -0.5, 0.5]]))
