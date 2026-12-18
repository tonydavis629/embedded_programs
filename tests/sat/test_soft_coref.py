"""Distribution-native coreference-consistency loss: it penalizes coreferent literals whose
key distributions disagree, so it trains the head to make coreferent reads share a sharp key."""
import torch

from embedded_programs.sat.reader.soft_coref import (
    coref_consistency_loss,
    keys_eq,
    soft_coref_sim,
)


def _oh(idx, n):
    return torch.nn.functional.one_hot(torch.tensor(idx), n).float().unsqueeze(0)


def test_soft_coref_sim_matches_hard_equality_on_onehot():
    """On one-hot axis distributions the soft overlap is exactly the hard key-equality matrix."""
    nc = (5, 6, 3)
    c0, c1, c2 = [0, 1, 0, 2], [1, 1, 1, 0], [2, 0, 2, 1]   # atoms 0 and 2 share a key
    sim = soft_coref_sim(_oh(c0, nc[0]), _oh(c1, nc[1]), _oh(c2, nc[2]))[0]
    cb = 128
    key = torch.tensor([[(a * cb + b) * cb + c for a, b, c in zip(c0, c1, c2)]])
    present = torch.ones(1, 4, dtype=torch.bool)
    hard = keys_eq(key, present)[0].float()
    assert torch.allclose(sim, hard, atol=1e-5)


def test_coref_loss_penalizes_split_coreferent_literals():
    """With real coreference (gold keys repeat), the loss is ~0 when distributions agree on the
    shared variable and large when coreferent occurrences predict DIFFERENT keys (the split
    failure). This is the signal that couples occurrences argmax coord-CE leaves independent."""
    nc, cb = (5, 6, 3), 128
    gc0 = [0, 0, 0, 1, 1, 1]                                 # two variables, three occurrences each
    gc1, gc2 = [0] * 6, [0] * 6
    gold_key = torch.tensor([[(a * cb + b) * cb + c for a, b, c in zip(gc0, gc1, gc2)]])
    present = torch.ones(1, 6, dtype=torch.bool)

    good = coref_consistency_loss(_oh(gc0, nc[0]), _oh(gc1, nc[1]), _oh(gc2, nc[2]), gold_key, present)
    bad_c0 = [0, 1, 2, 3, 4, 0]                              # every occurrence a distinct c0 -> sim 0
    bad = coref_consistency_loss(_oh(bad_c0, nc[0]), _oh(gc1, nc[1]), _oh(gc2, nc[2]), gold_key, present)
    assert good.item() < 0.05
    assert bad.item() > 1.0                                  # heavily-upweighted coreference miss

    q = torch.full((1, 6, nc[0]), 1 / nc[0], requires_grad=True)   # differentiable w.r.t. distributions
    loss = coref_consistency_loss(q, _oh(gc1, nc[1]), _oh(gc2, nc[2]), gold_key, present)
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
