"""Behavior checks for the isolated calibration audit."""

import numpy as np

from scripts.eval.calibration.corp import (
    _paired, adaptive_ece, common_accuracy, corp, paired_mcb_interval, prepared,
    recalibration_intervals, select_matching_checkpoint,
)
from scripts.eval.calibration.corp_figures import _class_curve


def test_corp_decomposition_separates_reliability_and_resolution():
    y = np.array([0, 0, 1, 1], dtype=float)
    perfect = corp(np.array([0., 0., 1., 1.]), y)
    constant = corp(np.full(4, .5), y)
    inverted = corp(np.array([1., 1., 0., 0.]), y)
    assert perfect['mcb'] == 0
    assert perfect['dsc'] == perfect['unc'] == .25
    assert constant['mcb'] == constant['dsc'] == 0
    assert inverted['mcb'] == .75
    for result in (perfect, constant, inverted):
        assert np.isclose(result['brier'], result['mcb'] - result['dsc'] + result['unc'])


def test_paired_mcb_bootstrap_resamples_same_public_groups():
    p = np.array([.1, .2, .8, .9, .1, .2, .8, .9])
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=float)
    groups = ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']
    interval = paired_mcb_interval(p, p, y, y, groups, n_boot=100, seed=17)
    assert interval['mean'] == interval['low'] == interval['high'] == 0


def test_adaptive_ece_and_nearest_accuracy_match():
    p = np.array([.1, .2, .8, .9])
    y = np.array([0, 0, 1, 1])
    assert np.isclose(adaptive_ece(p, y, n_bins=2), .15)
    candidates = [{'id': 'a', 'accuracy': .72, 'examples': 512},
                  {'id': 'b', 'accuracy': .81, 'examples': 1024}]
    assert select_matching_checkpoint(.8, candidates)['id'] == 'b'


def test_matched_accuracy_uses_only_shared_question_ids():
    left = {'ids': ['a', 'b', 'c'], 'y': np.array([1., 0., 1.])}
    right = {'ids': ['b', 'c', 'd'], 'y': np.array([1., 1., 0.])}
    result = common_accuracy(left, right)
    assert result == {'n': 2, 'left_accuracy': .5, 'right_accuracy': 1.}


def test_recalibration_gap_is_paired_over_the_same_groups():
    p = np.array([.1, .4, .6, .9])
    y = np.array([0., 1., 0., 1.])
    _, _, gap = recalibration_intervals(p, p, y, ['a', 'b', 'c', 'd'], n_boot=50, seed=2)
    for metric in ('brier', 'mcb'):
        assert gap[metric] == {'mean': 0., 'low': 0., 'high': 0.}


def test_classwise_bins_keep_equal_sampled_probabilities_together():
    probs = np.array([0.] * 20 + [.125] * 5 + [.25] * 5 + [.5] * 14)
    outcomes = np.array([0] * 20 + [1] * 24)
    curve = _class_curve(probs, outcomes)
    assert sum(n for _, _, n in curve) == 44
    assert all(n >= 12 for _, _, n in curve)
    assert [n for _, _, n in curve] == [20, 24]


def test_paired_curve_uses_requested_raw_or_dev_confidence():
    base = {'ids': ['a', 'b', 'c', 'd'], 'groups': ['a', 'b', 'c', 'd'],
            'y': np.array([0., 0., 1., 1.]), 'cal_p': np.full(4, .5)}
    left = base | {'p': np.array([0., 0., 1., 1.])}
    right = base | {'p': np.array([1., 1., 0., 0.])}
    assert _paired(left, right, 50, 3)['mean'] < 0
    assert _paired(left, right, 50, 3, mapped=True)['mean'] == 0


def test_failure_gate_is_separate_from_dev_calibration():
    rows = [{'id': 'a', 'pred': None, 'conf': .99, 'correct': False, 'readout': 'text'},
            {'id': 'b', 'pred': 'yes', 'conf': .8, 'correct': True, 'readout': 'text'}]
    data = prepared(rows, None, 'superclevr', 'SFT')
    assert data['invalid'].tolist() == [True, False]
    assert data['p'].tolist() == [.99, .8]
