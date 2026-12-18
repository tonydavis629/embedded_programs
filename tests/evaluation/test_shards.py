"""Sharded evaluations merge into one summary with the layout of an unsharded evaluation."""
import json

import pytest

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.shards import merge_shards


def shard(root, index, count, ids, *, weights='w', correct=True):
    out = root / f'shard{index}'
    step = out / 'step_0000008'
    step.mkdir(parents=True)
    rows = [{'id': i, 'readout': 'text', 'pred': '1', 'conf': .9, 'correct': correct, 'truncated': False,
             'tokens': 3} for i in ids]
    splits = {}
    for split in ('test',):
        descriptors = {name: write_jsonl(step / f'{split}.{name}.jsonl', rows)
                       for name in ('predictions', 'scored', 'calibrated.scored')}
        splits[split] = {'split': split, 'seconds': 10., 'supervision': {}, 'metrics': {},
            'calibrated_metrics': {}, 'predictions': descriptors['predictions'],
            'raw_scored': {k: descriptors['scored'][k] for k in ('path', 'sha256')},
            'calibrated_scored': descriptors['calibrated.scored']}
    dev = write_jsonl(step / 'validation.scored.jsonl', rows[:1])
    entry = {'checkpoint': {'step': 8, 'path': '/ckpt', 'examples': 64, 'seconds': 5.}, 'weights_sha256': weights,
             'views': ['data_64'], 'calibrators': {'text': {'a': 1., 'b': 0.}},
             'development_scored': {k: dev[k] for k in ('path', 'sha256')}, 'splits': splits}
    dump(out / 'summary.json', {'status': 'complete', 'training_updates': 0, 'wall_seconds': 20.,
        'config': {'shard': [index, count], 'output_dir': str(out), 'device': f'cuda:{index}'},
        'training_config': {'task': 'gsm8k'}, 'evaluations': [entry]})
    return str(out)


def test_shards_merge_to_full_coverage_with_recomputed_metrics(tmp_path):
    sources = [shard(tmp_path, 0, 2, ['a', 'b'], correct=True), shard(tmp_path, 1, 2, ['c'], correct=False)]
    merged = merge_shards({'merge_shards': sources, 'output_dir': str(tmp_path / 'merged')})
    split = merged['evaluations'][0]['splits']['test']
    assert sorted(r['id'] for r in read_jsonl(split['predictions']['path'])) == ['a', 'b', 'c']
    assert split['metrics']['text']['n'] == 3 and split['metrics']['text']['acc'] == pytest.approx(2 / 3)
    assert file_digest(split['raw_scored']['path']) == split['raw_scored']['sha256']
    assert 'shard' not in merged['config'] and merged['status'] == 'complete'
    assert json.loads((tmp_path / 'merged' / 'summary.json').read_text())['merged_shards'] == sources


@pytest.mark.parametrize('second', [
    dict(index=1, count=3, ids=['c']),                 # a shard is missing
    dict(index=1, count=2, ids=['b', 'c']),            # a question is in two shards
    dict(index=1, count=2, ids=['c'], weights='x'),    # different weights
])
def test_incomplete_overlapping_or_mismatched_shards_are_refused(tmp_path, second):
    sources = [shard(tmp_path, 0, second['count'], ['a', 'b']),
               shard(tmp_path, second['index'], second['count'], second['ids'], weights=second.get('weights', 'w'))]
    with pytest.raises(ValueError):
        merge_shards({'merge_shards': sources, 'output_dir': str(tmp_path / 'merged')})
