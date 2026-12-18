"""Equal-data publication must compare all methods at the same observed exposure."""
import copy
import math

import pytest


def records():
    return [{'config': {'task': 'clutrr', 'backbone': 'qwen', 'seed': 0, 'method': m},
             'pool': {'train': 'shared'}, 'presentations': 32768,
             'base': 'same', 'supervision': {'program_supervised': m == 'SFT'}}
            for m in ('SPACE', 'GRPO', 'SFT')]


def test_one_declared_seed_is_enough_and_program_supervision_is_preserved():
    from scripts.results.iso_data_results import validate_cohort
    rows = records()
    rows[0]['supervision']['program_supervised'] = True
    validate_cohort(rows, 32768, [0])
    assert rows[0]['supervision']['program_supervised']


@pytest.mark.parametrize('change', ['exposure', 'pool', 'base', 'missing_method', 'extra_seed'])
def test_unequal_or_incomplete_comparisons_are_rejected(change):
    from scripts.results.iso_data_results import validate_cohort
    rows = copy.deepcopy(records())
    if change == 'exposure':
        rows[0]['presentations'] = 32784
    elif change in ('pool', 'base'):
        rows[0][change] = 'different'
    elif change == 'missing_method':
        rows.pop()
    else:
        rows.append(rows[0] | {'config': rows[0]['config'] | {'seed': 1}})
    with pytest.raises(ValueError):
        validate_cohort(rows, 32768, [0])


def test_available_rows_still_require_equal_data_and_do_not_complete_a_cohort():
    from scripts.results.iso_data_results import validate_cohort
    rows = records()[:2]
    validate_cohort(rows, 32768, [0], allow_incomplete=True)
    with pytest.raises(ValueError):
        validate_cohort(rows, 32768, [0])
    rows[0]['presentations'] = 1024
    with pytest.raises(ValueError):
        validate_cohort(rows, 32768, [0], allow_incomplete=True)


@pytest.mark.parametrize('confidence', [1.000000001, -0.000000001, math.inf, math.nan])
def test_frozen_probability_validation_rejects_invalid_values(confidence):
    from embedded_programs.evaluation.matched_records import FrozenOutputs
    with pytest.raises(ValueError, match='not a probability'):
        FrozenOutputs.indexed([{'id': 'q', 'readout': 'soft', 'conf': confidence}],
                              [{'id': 'q', 'metadata': {}}], ('soft',), scored=False)
