import itertools

import torch

from embedded_programs.core.discrete_aggregate import mass_count_dp, mass_count_dp2


def test_mass_count_dp_equals_brute_force_poisson_binomial():
    g = torch.Generator().manual_seed(0)
    q = torch.rand(5, generator=g, dtype=torch.float64)
    expected = torch.zeros(6, dtype=torch.float64)
    for bits in itertools.product((0, 1), repeat=5):
        expected[sum(bits)] += torch.prod(torch.stack([q[i] if b else 1 - q[i] for i, b in enumerate(bits)]))
    got = mass_count_dp(q, 1 - q)
    assert torch.allclose(got, expected, atol=1e-12)
    assert torch.allclose(got.sum(), torch.ones((), dtype=torch.float64))


def test_mass_count_dp_keeps_unnormalized_total():
    g = torch.Generator().manual_seed(1)
    a, b = torch.rand(3, 4, generator=g, dtype=torch.float64), torch.rand(3, 4, generator=g, dtype=torch.float64)
    assert torch.allclose(mass_count_dp(a, b).sum(-1), (a + b).prod(-1))


def test_mass_count_dp2_equals_brute_force_on_four_items():
    g = torch.Generator().manual_seed(2)
    w = torch.rand(4, 4, generator=g, dtype=torch.float64)          # item x state (11, 10, 01, 00)
    expected = torch.zeros(5, 5, dtype=torch.float64)
    for states in itertools.product(range(4), repeat=4):
        a = sum(s in (0, 1) for s in states)
        b = sum(s in (0, 2) for s in states)
        expected[a, b] += torch.prod(torch.stack([w[i, s] for i, s in enumerate(states)]))
    got = mass_count_dp2(w[:, 0], w[:, 1], w[:, 2], w[:, 3])
    assert torch.allclose(got, expected, atol=1e-12)
    assert torch.allclose(mass_count_dp2(w[:, 0], w[:, 1], w[:, 2], w[:, 3], max_count=1), expected[:2, :2])
