"""Contract tests for the reader-calibration toolkit.

The toolkit only earns its place if (1) temperature scaling RECOVERS a known over-sharpness, (2) the
entropy gap is negative for an over-confident reader and ≈0 for a calibrated one, and (3) ECE is low
when confidence tracks accuracy and high when it does not.
"""
from __future__ import annotations

import random

import torch

from embedded_programs.evaluation.calibration import (
    calibration_report, entropy_gap, expected_calibration_error, fit_temperature, jensen_shannon)

DT = torch.float64


def test_jensen_shannon_matches_scipy():
    """JSD (nats) must equal scipy's jensenshannon distance squared, and be 0 for identical dists,
    symmetric, and ≤ ln 2 for disjoint dists."""
    from scipy.spatial.distance import jensenshannon
    rng = random.Random(0)
    for _ in range(200):
        d = rng.choice([2, 3, 4])
        p = [rng.random() + 1e-3 for _ in range(d)]
        q = [rng.random() + 1e-3 for _ in range(d)]
        sp, sq = sum(p), sum(q)
        p, q = [x / sp for x in p], [x / sq for x in q]
        ours = float(jensen_shannon(p, q))
        scipy_jsd = float(jensenshannon(p, q)) ** 2          # scipy returns the distance (sqrt)
        assert abs(ours - scipy_jsd) < 1e-9, (ours, scipy_jsd)
    # identical -> 0; symmetric; disjoint -> ln 2
    import math
    assert float(jensen_shannon([0.3, 0.7], [0.3, 0.7])) < 1e-12
    a, b = [0.2, 0.5, 0.3], [0.6, 0.1, 0.3]
    assert abs(float(jensen_shannon(a, b)) - float(jensen_shannon(b, a))) < 1e-12
    assert abs(float(jensen_shannon([1.0, 0.0], [0.0, 1.0])) - math.log(2)) < 1e-9


def _gold_logits(rng, n, d):
    """n gold posteriors (soft) + the raw logits that produce them at T=1."""
    z = [torch.tensor([rng.gauss(0, 1.2) for _ in range(d)], dtype=DT) for _ in range(n)]
    g = [torch.softmax(zi, dim=-1) for zi in z]
    return z, g


def test_temperature_recovers_known_oversharpness():
    """If the reader's logits are the gold logits scaled UP by T0 (sharper than gold), fitting the
    temperature must recover ≈T0 (so dividing by it restores the gold shape)."""
    rng = random.Random(0)
    gold_z, gold_post = _gold_logits(rng, 400, 3)
    T0 = 2.5
    reader_z = [z * T0 for z in gold_z]                         # over-sharp by T0
    T = fit_temperature(reader_z, gold_post)
    assert abs(T - T0) < 0.2, T


def test_entropy_gap_sign():
    """Over-confident reader ⇒ predicted entropy < gold entropy (gap < 0); calibrated ⇒ gap ≈ 0."""
    rng = random.Random(1)
    gold_z, gold_post = _gold_logits(rng, 300, 3)
    sharp = [torch.softmax(z * 3.0, dim=-1) for z in gold_z]
    eg_sharp = entropy_gap(sharp, gold_post)
    eg_cal = entropy_gap(gold_post, gold_post)
    assert eg_sharp["entropy_gap"] < -0.05, eg_sharp
    assert abs(eg_cal["entropy_gap"]) < 1e-9, eg_cal


def test_ece_low_when_calibrated_high_when_overconfident():
    rng = random.Random(2)
    gold_z, gold_post = _gold_logits(rng, 600, 3)
    cal = calibration_report(gold_z, gold_post)                 # reader == gold ⇒ calibrated to soft gold
    sharp_z = [z * 5.0 for z in gold_z]                         # confidently sharper than gold
    over = calibration_report(sharp_z, gold_post)
    assert cal.ece < 0.03, cal.ece                             # matching the soft gold is calibrated
    assert cal.ece < over.ece, (cal.ece, over.ece)
    # the fitted temperature on the over-sharp reader cuts its ECE back down
    T = fit_temperature(sharp_z, gold_post)
    fixed = calibration_report(sharp_z, gold_post, temperature=T)
    assert fixed.ece < over.ece, (fixed.ece, over.ece)


def test_report_runs_and_bins_sum():
    rng = random.Random(3)
    z, g = _gold_logits(rng, 120, 2)
    rep = calibration_report(z, g)
    assert rep.n == 120
    assert sum(b["n"] for b in rep.bins) == 120
    assert "ECE" in rep.summary()
