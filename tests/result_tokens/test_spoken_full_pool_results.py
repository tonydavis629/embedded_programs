"""Full-pool publication must reject sampled or differently frozen results."""
import pytest
from scripts.eval.result_tokens.spoken_full_pool_results import validate_result


def result(n=5794, reader='reader'):
    return {'config': {'task':'cub','backbone':'qwen'},
            'reader_artifact': {'sha256': reader},
            'selection': {'speaker_sha256':'speaker'},
            'metrics': {'metric_version':'emitted_result_v2','n':n}}


def test_full_pool_size_is_required():
    with pytest.raises(ValueError, match='full pool'):
        validate_result(result(2000), result(), 5794)


def test_frozen_reader_and_speaker_cannot_change():
    with pytest.raises(ValueError, match='reader'):
        validate_result(result(reader='different'), result(), 5794)
    changed=result(); changed['selection']['speaker_sha256']='different'
    with pytest.raises(ValueError, match='speaker'):
        validate_result(changed, result(), 5794)


def test_matching_full_pool_is_accepted():
    validate_result(result(), result(), 5794)


def test_new_frozen_pair_does_not_require_an_old_sample():
    from scripts.eval.result_tokens.spoken_full_pool import verified_archive
    assert verified_archive({'evaluation':{}})==([],None,None)
