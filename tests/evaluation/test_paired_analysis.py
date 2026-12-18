"""Paired inference uses whole groups and keeps training seeds separate."""
import pytest

from embedded_programs.evaluation.paired_analysis import paired_summary


def rows(soft, commit, groups):
    return [{"id": str(i), "group": group, "readout": mode, "correct": bool(y),
             "conf": .75, "pred": str(y)}
            for i, (a, b, group) in enumerate(zip(soft, commit, groups))
            for mode, y in (("soft", a), ("commit", b))]


def test_seed_average_is_not_best_seed_or_a_larger_independent_test_sample():
    a = rows([1, 1, 1, 1], [0, 0, 0, 0], ['p', 'p', 'q', 'q'])
    b = rows([0, 0, 0, 0], [1, 1, 1, 1], ['p', 'p', 'q', 'q'])
    report = paired_summary({'a': a, 'b': list(reversed(b))}, n_boot=100)
    assert report['n'] == 4 and report['n_groups'] == 2 and report['n_seeds'] == 2
    assert report['mean']['soft']['acc'] == .5
    assert report['delta_ci']['low'] == report['delta_ci']['high'] == 0
    assert report['seed_sd']['delta_acc'] > 1


def test_cluster_interval_does_not_treat_repeated_questions_as_independent():
    data = rows([1] * 30 + [0], [0] * 30 + [1], ['p'] * 30 + ['q'])
    result = paired_summary({'a': data}, n_boot=500)
    assert result['delta_ci']['low'] == -1 and result['delta_ci']['high'] == 1
    assert result['mean']['soft']['acc'] == pytest.approx(30 / 31)


def test_unmatched_or_duplicate_pairs_are_rejected():
    data = rows([1, 0], [0, 1], ['p', 'q'])
    with pytest.raises(ValueError, match='pool'):
        paired_summary({'a': data, 'b': data[:-2]}, n_boot=100)
    with pytest.raises(ValueError, match='duplicate'):
        paired_summary({'a': data + data[:1]}, n_boot=100)


def test_ece_is_computed_per_seed_before_averaging_and_bootstraps_whole_groups():
    a = rows([1, 1], [0, 0], ['p', 'p'])
    b = rows([0, 0], [1, 1], ['p', 'p'])
    for row in a + b:
        row['conf'] = .75 if row['readout'] == 'soft' else .5
    report = paired_summary({'a': a, 'b': b}, n_boot=100)
    # Pooling all fitted seeds before ECE would incorrectly give Soft ECE=.25.
    assert report['mean']['soft']['ece'] == .5
    ece = report['confidence_ci']['ece']
    assert ece['soft']['mean'] == ece['soft']['low'] == ece['soft']['high'] == .5
    assert ece['soft_minus_commit']['low'] == ece['soft_minus_commit']['high'] == 0.
    brier = report['confidence_ci']['brier']['soft_minus_commit']
    assert brier['mean'] == brier['low'] == brier['high'] == .0625


def test_calibration_interval_retains_group_dependence_and_readout_pairing():
    data = rows([1] * 30 + [0], [1] * 30 + [0], ['p'] * 30 + ['q'])
    for row in data:
        row['conf'] = .9 if row['readout'] == 'soft' else .5
    report = paired_summary({'a': data}, n_boot=500)
    ece = report['confidence_ci']['ece']['soft_minus_commit']
    assert ece['low'] == pytest.approx(-.4) and ece['high'] == pytest.approx(.4)
    assert ece['mean'] == pytest.approx(report['mean']['soft']['ece'] - report['mean']['commit']['ece'])
    brier = report['confidence_ci']['brier']['soft_minus_commit']
    assert brier['low'] == pytest.approx(-.24) and brier['high'] == pytest.approx(.56)


def test_method_comparisons_use_the_same_paired_seed_and_group_statistics():
    original = rows([1, 0, 1], [0, 1, 0], ['image_a', 'image_a', 'image_b'])
    named = [{**r, 'readout': {'soft': 'SPACE', 'commit': 'GRPO'}[r['readout']]} for r in original]
    reference = paired_summary({'0': original, '1': original}, n_boot=100)
    result = paired_summary({'0': named, '1': named}, modes=('SPACE', 'GRPO'), n_boot=100)
    assert result['mean']['SPACE'] == reference['mean']['soft']
    assert result['delta_ci'] == reference['delta_ci']
    assert result['per_seed']['0']['SPACE_only_correct'] == 2
    assert result['per_seed']['0']['GRPO_only_correct'] == 1
    assert result['confidence_ci']['ece']['SPACE_minus_GRPO'] == reference['confidence_ci']['ece']['soft_minus_commit']
    with pytest.raises(ValueError, match='two distinct'):
        paired_summary({'0': named}, modes=('SPACE', 'SPACE'), n_boot=100)
