"""A declared replay tolerance on the same host needs a named training-environment reason."""
import pytest

from embedded_programs.evaluation.checkpoints import cross_host_allowance

TOL = {'max_changed_fraction': 0.02, 'max_absolute_confidence_change': 0.03}
REASON = 'training hid causal_conv1d; evaluation uses causal_conv1d 1.7.0'
DRIFT = {'n': 128, 'changed_answers': 0, 'max_absolute_confidence_change': 0.0078}
HOST = {'path': '/other/host/qwen.json', 'sha256': 'x'}


def test_same_host_with_reason_applies_declared_tolerance_and_records_it():
    out = cross_host_allowance(DRIFT, TOL, None, [], REASON)
    assert out['replay_reproduction'] == 'within_declared_tolerance_for_training_environment'
    assert out['replay_tolerance_reason'] == REASON and out['tolerance'] == TOL and out['changed_fraction'] == 0


def test_same_host_without_reason_is_still_refused():
    with pytest.raises(ValueError, match='covers only a transfer between hosts'):
        cross_host_allowance(DRIFT, TOL, None, [])
    with pytest.raises(ValueError, match='covers only a transfer between hosts'):
        cross_host_allowance(DRIFT, TOL, None, [], None)


@pytest.mark.parametrize('bad', ['', '   ', True, {'reason': REASON}])
def test_empty_or_non_text_reason_is_refused(bad):
    with pytest.raises(ValueError, match='must name the training-environment difference'):
        cross_host_allowance(DRIFT, TOL, None, [], bad)


def test_reason_does_not_widen_the_declared_tolerance():
    over = {'n': 128, 'changed_answers': 3, 'max_absolute_confidence_change': 0.01}  # 2.3% of answers
    with pytest.raises(ValueError, match='exceeds the declared'):
        cross_host_allowance(over, TOL, None, [], REASON)
    over = {'n': 128, 'changed_answers': 0, 'max_absolute_confidence_change': 0.031}
    with pytest.raises(ValueError, match='exceeds the declared'):
        cross_host_allowance(over, TOL, None, [], REASON)


def test_reason_without_declared_tolerance_is_refused():
    with pytest.raises(ValueError, match='development predictions changed'):
        cross_host_allowance(DRIFT, None, None, [], REASON)


def test_exact_and_cross_host_paths_are_unchanged():
    exact = {'n': 128, 'changed_answers': 0, 'max_absolute_confidence_change': 0.0005}
    assert cross_host_allowance(exact, None, None, []) == {'replay_reproduction': 'exact'}
    assert cross_host_allowance(exact, TOL, None, [], REASON) == {'replay_reproduction': 'exact'}
    for reason in (None, REASON):
        out = cross_host_allowance(DRIFT, TOL, HOST, ['f.py'], reason)
        assert out == {'replay_reproduction': 'within_declared_cross_host_tolerance', 'tolerance': TOL,
                       'changed_fraction': 0.0, 'host_base_identity': HOST, 'changed_training_source_files': ['f.py']}
