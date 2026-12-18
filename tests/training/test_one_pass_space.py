"""One-pass SPACE training updates both reader and head, without labels at inference."""
from types import SimpleNamespace

import torch


def test_sat_prediction_never_prepares_training_labels(monkeypatch):
    from embedded_programs.sat.space import SatSpace
    import embedded_programs.sat.readout as readout

    backend = object.__new__(SatSpace)
    backend.model, backend.reader = torch.nn.Identity(), torch.nn.Identity()
    backend.tokenizer, backend.cfg = None, {'ks': [32]}
    def forbidden(*args):
        raise AssertionError('inference opened training supervision')
    backend.training_items = forbidden
    rows = [{'id': 'public', 'input': {'conditions': ['A is red.']}, 'metadata': {}}]
    expected = [{'id': 'public', 'readout': 'soft', 'pred': True, 'conf': .7},
                {'id': 'public', 'readout': 'commit', 'pred': False, 'conf': .4}]
    def predict(reader, tokenizer, public, cfg):
        assert public == rows and 'answer' not in public[0]
        return {'32': expected}, {}
    monkeypatch.setattr(readout, 'predict_batch', predict)
    assert backend.predict(rows) == expected


def test_one_pass_stream_uses_every_example_once_including_partial_last_batch():
    from embedded_programs.evaluation.paper_study.protocol import ExampleStream
    stream = ExampleStream(19, seed=17)
    batches = [stream.take(min(8, 19 - seen)) for seen in range(0, 19, 8)]
    assert list(map(len, batches)) == [8, 8, 3]
    assert sorted(i for batch in batches for i in batch) == list(range(19))
