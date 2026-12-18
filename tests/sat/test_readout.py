"""SAT sweep keeps public-input failures in every beam's evaluation pool."""
import torch
import pytest

from embedded_programs.sat.readout import predict_batch


@pytest.mark.parametrize('readout', ['paired', 'soft', 'commit'])
def test_every_beam_keeps_failed_inputs_without_reference_arguments(monkeypatch, readout):
    import embedded_programs.sat.readout as module
    monkeypatch.setattr(module, 'prompt_ids', lambda tok, row: [1, 2, 3])
    rows = [{'id': str(i), 'input': {'conditions': ['public condition'] * n},
             'metadata': {'group': str(i)}} for i, n in enumerate([1, 1, 5])]
    class Reader:
        def __call__(self, ids, mask, *, ks, profile, readout):
            assert len(ids) == 2
            value = {'p_sat': torch.tensor([.6, .7]), 'argmax_verdict': torch.tensor([0., 1.]),
                'committed_conf': torch.tensor([.3, .4]), 'retained_mass': torch.tensor([.8, .9]),
                'hypotheses': torch.tensor([8, 8]), 'detected_conditions': torch.tensor([1, 0])}
            return {'by_k': {str(k): value for k in ks},
                    'timing': {'reader_seconds': 1., 'execution_seconds': {str(k): 2. for k in ks}}}
    cfg = {'ks': [1, 8, 32, 128], 'max_seq_len': 5, 'm_max': 4, 'device': 'cpu', 'readout': readout}
    class Tokenizer:
        pad_token_id = 0
    result, timing = predict_batch(Reader(), Tokenizer(), rows, cfg)
    assert timing['reader_seconds'] == 1.
    for k, predictions in result.items():
        modes = ['soft', 'commit'] if readout == 'paired' else [readout]
        assert len(predictions) == 3 * len(modes)
        assert not any('correct' in p or 'gold' in p for p in predictions)
        assert [p['readout'] for p in predictions[:len(modes)]] == modes
        assert all(p['pred'] is (p['readout'] == 'soft') for p in predictions[:len(modes)])
        assert all(p['pred'] is None and p['preparation_failure'] for p in predictions[len(modes):])
