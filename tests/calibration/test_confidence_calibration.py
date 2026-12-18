"""Post-hoc confidence learns from development outcomes and never changes answers."""
import pytest

from embedded_programs.evaluation.confidence_calibration import fit_calibrator, apply_calibrator


def rows(prefix, confidences, outcomes):
    return [{'id': prefix + str(i), 'group': prefix, 'readout': 'soft', 'conf': c,
             'correct': bool(y), 'pred': 'unchanged answer'} for i, (c, y) in enumerate(zip(confidences, outcomes))]


def test_constant_overconfidence_can_be_calibrated_without_fitting_test_outcomes():
    dev = rows('dev', [.99] * 40, [1, 0] * 20)
    fitted = fit_calibrator(dev, split='validation')
    test = rows('test', [.99, .99], [1, 0])
    transformed = apply_calibrator(test, fitted)
    assert transformed[0]['conf'] == pytest.approx(.5, abs=.01)
    assert transformed[0]['conf'] == transformed[1]['conf']
    assert [r['pred'] for r in transformed] == [r['pred'] for r in test]
    assert [r['correct'] for r in transformed] == [r['correct'] for r in test]
    flipped = [{**r, 'correct': not r['correct']} for r in test]
    assert [r['conf'] for r in apply_calibrator(flipped, fitted)] == [r['conf'] for r in transformed]


def test_test_fit_and_overlapping_groups_are_rejected():
    dev = rows('dev', [.8, .8], [1, 0])
    with pytest.raises(ValueError, match='development'):
        fit_calibrator(dev, split='test')
    fitted = fit_calibrator(dev, split='validation')
    with pytest.raises(ValueError, match='overlap'):
        apply_calibrator([{**dev[0], 'id': 'different question, same passage'}], fitted)


def test_confidence_order_is_preserved_and_failed_calls_keep_zero_confidence():
    dev = rows('dev', [.2, .4, .6, .8] * 10, [0, 0, 1, 1] * 10)
    fitted = fit_calibrator(dev, split='validation')
    test = rows('test', [.01, .3, .6, .99], [0] * 4)
    transformed = apply_calibrator(test, fitted)
    assert [r['conf'] for r in transformed] == sorted(r['conf'] for r in transformed)
    assert apply_calibrator([{**test[0], 'pred': None}], fitted)[0]['conf'] == 0.
