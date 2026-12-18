import itertools

import numpy as np
import torch
import torch.nn.functional as F

from embedded_programs.evaluation.readout_diagnostics import ClutrrChart, auroc, vote
from embedded_programs.clutrr.algebra import KinshipAlgebra
from embedded_programs.clutrr.program import KinshipExecutor
from tests.resources import needs_clutrr_rules


@needs_clutrr_rules
def test_commit_counts_match_the_frozen_executor_on_one_hot_edges():
    algebra = KinshipAlgebra()
    chart, executor = ClutrrChart(algebra), KinshipExecutor(algebra).double()
    rng = np.random.default_rng(0)
    for _ in range(100):
        labels = rng.integers(0, 14, rng.integers(2, 7))
        law = executor(F.one_hot(torch.tensor(labels), 14).double()[None])[0].numpy()
        counts = chart.counts(tuple(labels))
        assert chart.answer(labels) == (int(law.argmax()) if law.sum() > 0 else None)
        if counts.sum():
            assert np.allclose(counts / counts.sum(), law)


@needs_clutrr_rules
def test_legal_map_is_the_most_probable_labeling_with_a_legal_bracketing():
    algebra = KinshipAlgebra()
    chart = ClutrrChart(algebra)
    rng = np.random.default_rng(1)
    for _ in range(20):
        length = int(rng.integers(2, 4))
        beliefs = rng.dirichlet(np.full(14, .3), length)
        legal = [labels for labels in itertools.product(range(14), repeat=length) if chart.counts(labels).sum()]
        best = max(legal, key=lambda labels: np.prod(beliefs[np.arange(length), labels]))
        assert chart.legal_map(beliefs) == best


def test_vote_ignores_illegal_draws_and_auroc_orders_scores():
    rng = np.random.default_rng(0)
    assert vote([None, 3, 3, 1], rng)[0] == 3
    assert vote([None, None], rng)[0] is None
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.
    assert auroc([1., 1., 1., 1.], [False, True, False, True]) == .5
