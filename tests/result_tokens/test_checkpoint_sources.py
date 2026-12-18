"""Published readbacks preserve their checkpoint's family, depth and token inputs."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from embedded_programs.result_tokens.checkpoints import load_readback
from embedded_programs.result_tokens.tasks import SuperClevrResult
from tests.result_tokens.test_result_readback import TinyLM


def test_cub_readback_uses_saved_depth_and_qwen_image_tokens(tmp_path, monkeypatch):
    from embedded_programs.evaluation import language_retention
    from embedded_programs.cub import readout as cub_readout

    features = tmp_path / 'features.json'
    features.write_text(json.dumps({'config': {'max_image_pixels': 401408}}))
    checkpoint = tmp_path / 'epoch_040.pt'
    torch.save({'args': {'read_layer': 2, 'n_img': 7, 'database_root': 'birds',
                        'feature_summary': str(features)}}, checkpoint)
    backbone = TinyLM()
    backbone.get_input_embeddings = lambda: backbone.embed
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda name: 5 if name == '<|image_pad|>' else 6)
    monkeypatch.setattr(language_retention, 'load_checkpoint',
                        lambda *_: (backbone, tokenizer, {}))

    class Reader(nn.Module):
        scale, temperature = 1., 1.
        def __init__(self):
            super().__init__()
            self.head = SimpleNamespace(posterior=lambda states, mask, temp: states.sum(1))
        def tool(self, value):
            return value
        def answer_law(self, posterior, *, mode):
            return posterior.softmax(-1)

    monkeypatch.setattr(cub_readout, 'load_reader', lambda *a, **k: Reader())
    entry = {'task': 'cub', 'family': 'qwen', 'feature_checkpoint': str(checkpoint)}
    model, _, cfg, _ = load_readback(entry, device='cpu')
    assert model.read_layer == 2 and cfg['max_image_pixels'] == 401408
    value = model.program(torch.tensor([[[2., 0.], [0., 9.]]]),
                          torch.tensor([[5, 6]]), torch.ones(1, 2, dtype=torch.bool))
    assert torch.allclose(value, torch.tensor([[2., 0.]]).softmax(-1))


def test_reader_hash_mismatch_fails_before_loading_a_backbone(tmp_path, monkeypatch):
    from embedded_programs.evaluation import language_retention
    path = tmp_path / 'weights.pt'
    path.write_bytes(b'changed weights')
    monkeypatch.setattr(language_retention, 'load_checkpoint',
                        lambda *_: pytest.fail('loaded an unverified reader'))
    entry = {'reader_artifact': {'path': str(path), 'sha256': hashlib.sha256(b'original').hexdigest()}}
    with pytest.raises(ValueError, match='reader checkpoint'):
        load_readback(entry, device='cpu')


def test_superclevr_lexical_readback_receives_public_token_ids(monkeypatch):
    from embedded_programs.superclevr.reader import reader
    from embedded_programs.superclevr.program.scene_belief import SceneBelief

    class Head(nn.Module):
        def forward(self, hidden, mask, ids):
            return ids[:, :2].float(), hidden.new_zeros(len(ids), 1)

    monkeypatch.setattr(reader, 'mixture_law',
        lambda inventory, scene, belief, **kw: SimpleNamespace(mass=belief.skel_logp.exp()))
    parts = SimpleNamespace(part_space=SimpleNamespace(names=['part'], n_states=2),
                            head=lambda *a: pytest.fail('empty crops must not run a part head'))
    program = SuperClevrResult(Head(), parts, None)
    scene = SceneBelief(torch.ones(1, 1), torch.ones(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
    result = program(torch.zeros(1, 2, 4), torch.tensor([[2, 3]]), torch.ones(1, 2),
                     scene=scene, crops=[], positions=None, crop_mask=None, shapes=None,
                     image_rows=torch.tensor([], dtype=torch.long), object_slots=torch.tensor([], dtype=torch.long))
    assert torch.allclose(result, torch.tensor([[2., 3.]]).softmax(-1))


def test_sat_readback_preserves_strict_half_threshold_and_preparation_failure(monkeypatch):
    from embedded_programs.result_tokens.tasks import SatResult
    from embedded_programs.sat.reader import extractor, verdict_marginal
    from embedded_programs.result_tokens.data import result_vocabulary
    from scripts.eval.result_tokens.adherence import program_answer

    reader = SimpleNamespace(head=nn.Identity(), spans=lambda ids: (None, None), dpll=None, k=32)
    monkeypatch.setattr(extractor, 'head_logits', lambda *a: (None, torch.ones(5, 2, dtype=torch.bool)))
    monkeypatch.setattr(verdict_marginal.PairedSatReader, 'execute_beliefs',
        lambda *a, **k: {'p_sat': torch.tensor([.49, .5, .51, float('nan'), .9])})
    result = SatResult(reader)(torch.zeros(5, 3, 4), torch.zeros(5, 3, dtype=torch.long),
        torch.ones(5, 3, dtype=torch.bool), condition_count=torch.tensor([2, 2, 2, 2, 3]),
        preparation_valid=torch.ones(5, dtype=torch.bool))
    vocab = result_vocabulary('sat', {})
    assert [program_answer('sat', r, vocab) for r in result] == [
        'UNSAT', 'UNSAT', 'SAT', 'UNRESOLVED', 'UNRESOLVED']


def test_sat_public_corpus_keeps_invalid_rows_without_opening_labels(tmp_path, monkeypatch):
    from embedded_programs.result_tokens.data import ReadbackCorpus
    from embedded_programs.sat import readout as sat_readout
    public = tmp_path / 'public.jsonl'
    public.write_text(json.dumps({'id': 'one', 'input': {'conditions': ['a', 'b']}}) + '\n')
    spec = {'inputs': {'path': str(public)}, 'answers': {'path': str(tmp_path / 'absent')}}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'splits': {'train': spec, 'validation': spec}}))
    monkeypatch.setattr(sat_readout, 'prompt_ids', lambda *a: [3, 4, 5])
    corpus = ReadbackCorpus({'task': 'sat'}, {'manifest': str(manifest), 'max_seq_len': 2, 'm_max': 1},
                            None, None, supervision=False)
    row = corpus.splits['validation'][0]
    assert row['id'] == 'one' and row['condition_count'] == 2
    assert not row['preparation_valid'] and 'answer' not in row
