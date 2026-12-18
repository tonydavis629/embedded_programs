"""Matched clocks use measured cumulative costs, not accuracy or GPU normalization."""
import copy
import json

import pytest


def case(tmp_path):
    record = {'directory': str(tmp_path), 'config': {'task': 'cub', 'backbone': 'gemma',
        'method': 'GRPO', 'data_marks': [5395], 'execution_host': {'devices': [{'name': 'NVIDIA B200'}]}},
        'summary': {'budget': {'examples': 5395, 'initial_seconds': 10., 'seconds': 990.}},
        'accounting': {'selection': [{'validation_acc': 1., 'path': 'step3'}], 'checkpoints': [
            {'path': 'step0', 'step': 0, 'seconds': 10., 'examples': 0},
            {'path': 'step1', 'step': 1, 'seconds': 103., 'examples': 8},
            {'path': 'step2', 'step': 2, 'seconds': 196., 'examples': 16},
            {'path': 'step3', 'step': 3, 'seconds': 292., 'examples': 24},
            {'path': 'final', 'step': 675, 'seconds': 1000., 'examples': 5395}]}}
    spec = {'task': 'cub', 'backbone': 'gemma', 'data_presentations': 5395,
        'full_cost_seconds': {'SPACE': 229.446, 'SFT': 3666.720, 'GRPO': None},
        'measurement_source': 'User-provided H100 measurements; local GRPO B200 clock.'}
    (tmp_path / "history.jsonl").write_text("".join(json.dumps({"step": c["step"], "seconds": 100., "budget": {"initial_seconds": 10., "seconds": c["seconds"] - 10.}}) + "\n" for c in record["accounting"]["checkpoints"] if c["step"]))
    return record, spec


def test_clock_budget_uses_main_crossing_rule_and_records_overshoot(tmp_path):
    from embedded_programs.evaluation.checkpoints import fixed_training_clock_schedule
    record, spec = case(tmp_path)
    result = fixed_training_clock_schedule(record, spec)
    view = result['views'][0]
    assert view['checkpoint']['path'] == 'step3'
    assert view['ceiling_seconds'] == 229.446
    assert view['cutoff_overshoot_seconds'] == pytest.approx(62.554)
    assert view['budget_fraction_of_full_run'] == pytest.approx(.229446)
    assert result['compute_unit'] == 'training_clock_seconds'
    assert result['hardware_normalized'] is False


def test_cheapest_method_uses_final_weights_and_fraction_one(tmp_path):
    from embedded_programs.evaluation.checkpoints import fixed_training_clock_schedule
    record, spec = case(tmp_path)
    spec['full_cost_seconds']['SPACE'] = 2000.
    result = fixed_training_clock_schedule(record, spec)['views'][0]
    assert result['checkpoint']['path'] == 'final'
    assert result['ceiling_seconds'] == 1000.
    assert result['budget_fraction_of_full_run'] == 1.


@pytest.mark.parametrize('change', ['dataset', 'backbone', 'exposure', 'missing_other_cost', 'negative_cost'])
def test_clock_comparison_requires_matching_cohort_and_available_costs(change, tmp_path):
    from embedded_programs.evaluation.checkpoints import fixed_training_clock_schedule
    record, spec = case(tmp_path)
    spec = copy.deepcopy(spec)
    if change == 'dataset':
        spec['task'] = 'sat'
    elif change == 'backbone':
        spec['backbone'] = 'qwen'
    elif change == 'exposure':
        spec['data_presentations'] = 3200
    elif change == 'missing_other_cost':
        spec['full_cost_seconds']['SFT'] = None
    else:
        spec['full_cost_seconds']['SPACE'] = -1.
    with pytest.raises(ValueError):
        fixed_training_clock_schedule(record, spec)


def test_missing_exact_crossing_weights_never_use_later_weights(tmp_path):
    from embedded_programs.evaluation.checkpoints import fixed_training_clock_schedule
    record, spec = case(tmp_path)
    record['accounting']['checkpoints'] = [c for c in record['accounting']['checkpoints'] if c['step'] != 3]
    with pytest.raises(ValueError, match='crossing'):
        fixed_training_clock_schedule(record, spec)
