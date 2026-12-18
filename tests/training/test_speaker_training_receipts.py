import pytest
from scripts.eval.result_tokens.speaker_training_receipts import new_history


def test_continuation_counts_only_new_updates_with_repeated_stage_names():
    parent = {'history': [{'stage': 'readback_training', 'step': 1, 'kind': 'task_response'}]}
    child = {'resumed_updates': 1, 'history': parent['history'] + [
        {'stage': 'readback_training', 'step': 1, 'kind': 'result_replay'},
        {'stage': 'mixed_recovery_1', 'step': 1, 'kind': 'pretraining'},
        {'stage': 'mixed_recovery_1', 'step': 2, 'kind': 'result_replay'}]}
    assert len(new_history(child, parent)) == 3
    assert new_history(child, parent)[0]['kind'] == 'result_replay'


def test_inconsistent_inherited_history_is_rejected():
    parent = {'history': [{'stage': 'readback_training', 'step': 1}]}
    child = {'resumed_updates': 1, 'history': [{'stage': 'readback_training', 'step': 2}]}
    with pytest.raises(ValueError, match='inherited'):
        new_history(child, parent)
