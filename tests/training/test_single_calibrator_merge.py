"""Shards can fit different calibrators; a declared rule merges them with one shard's calibrator."""
import json

import pytest

from embedded_programs.evaluation.paper_study.data import read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.shards import merge_shards

RULE = {'shard': 0, 'reason': 'B200 development passes differ between processes'}


def calibrator(slope, intercept):
    return {'text': {'kind': 'monotone logistic correctness calibration', 'fit_readout': 'text', 'fit_ids': ['d'],
                     'fit_groups': ['dev'], 'epsilon': 1e-6, 'slope': slope, 'intercept': intercept, 'status': 'fitted'}}


def shard(root, index, ids, fitted, rule=None):
    out = root / f'shard{index}'
    step = out / 'step_0000008'
    step.mkdir(parents=True)
    rows = [{'id': i, 'group': i, 'readout': 'text', 'pred': '1', 'conf': .8, 'correct': n % 2 == 0,
             'truncated': False} for n, i in enumerate(ids)]
    own = [{**r, 'conf': .5} for r in rows]  # what the shard's own calibrator gave
    files = {'predictions': write_jsonl(step / 'test.predictions.jsonl', rows),
             'raw_scored': write_jsonl(step / 'test.scored.jsonl', rows),
             'calibrated_scored': write_jsonl(step / 'test.calibrated.scored.jsonl', own)}
    dev = write_jsonl(step / 'validation.scored.jsonl', [{'id': 'd', 'shard': index}])
    entry = {'checkpoint': {'step': 8}, 'weights_sha256': 'w', 'views': ['data_64'], 'calibrators': fitted,
             'development_scored': dev, 'development_replay': {'changed_answers': index},
             'splits': {'test': {'seconds': 1., 'supervision': {}} | files}}
    config = {'shard': [index, 2], 'output_dir': str(out)} | ({'single_calibrator': rule} if rule else {})
    dump(out / 'summary.json', {'status': 'complete', 'wall_seconds': 2., 'config': config,
                                'training_config': {'task': 't'}, 'evaluations': [entry]})
    return str(out)


def two(tmp_path, rule=None):
    return [shard(tmp_path, 0, ['a', 'b'], calibrator(1., 0.), rule), shard(tmp_path, 1, ['c'], calibrator(.5, -1.), rule)]


def test_different_calibrators_are_still_refused_without_the_rule(tmp_path):
    with pytest.raises(ValueError, match='calibrators'):
        merge_shards({'merge_shards': two(tmp_path), 'output_dir': str(tmp_path / 'm')})


@pytest.mark.parametrize('where', ['merge', 'shards'])
def test_rule_applies_one_calibrator_and_keeps_every_shard_calibrator(tmp_path, where):
    sources = two(tmp_path, RULE if where == 'shards' else None)
    cfg = {'merge_shards': sources, 'output_dir': str(tmp_path / 'm')} | ({'single_calibrator': RULE} if where == 'merge' else {})
    merged = merge_shards(cfg)
    e = merged['evaluations'][0]
    rows = read_jsonl(e['splits']['test']['calibrated_scored']['path'])
    assert [r['conf'] for r in rows] == pytest.approx([.8] * 3)  # slope 1, intercept 0 leaves 0.8 unchanged
    assert [r['raw_conf'] for r in rows] == pytest.approx([.8] * 3)
    assert e['splits']['test']['metrics']['text']['acc'] == e['splits']['test']['calibrated_metrics']['text']['acc']
    assert e['calibrators'] == calibrator(1., 0.) and e['shard_calibrators'] == [calibrator(1., 0.), calibrator(.5, -1.)]
    assert [c['shard'] for c in e['calibrator_candidates']] == [[0, 2], [1, 2]]
    assert e['calibrator_candidates'][1]['splits']['test']['text']['ece'] != e['calibrator_candidates'][0]['splits']['test']['text']['ece']
    assert read_jsonl(e['development_scored']['path']) == [{'id': 'd', 'shard': 0}]
    assert [r['changed_answers'] for r in e['shard_development_replays']] == [0, 1]
    assert merged['config']['single_calibrator'] == RULE


def test_rule_can_name_another_shard(tmp_path):
    merged = merge_shards({'merge_shards': two(tmp_path), 'output_dir': str(tmp_path / 'm'),
                           'single_calibrator': RULE | {'shard': 1}})
    assert merged['evaluations'][0]['calibrators'] == calibrator(.5, -1.)


@pytest.mark.parametrize('rule', [{'shard': 0}, {'shard': 0, 'reason': ' '}, {'shard': 2, 'reason': 'x'}, 'shard 0'])
def test_rule_without_reason_or_with_unknown_shard_is_refused(tmp_path, rule):
    with pytest.raises(ValueError, match='single_calibrator'):
        merge_shards({'merge_shards': two(tmp_path), 'output_dir': str(tmp_path / 'm'), 'single_calibrator': rule})


def test_merge_and_shard_rules_must_agree(tmp_path):
    with pytest.raises(ValueError, match='different single_calibrator'):
        merge_shards({'merge_shards': two(tmp_path, RULE), 'output_dir': str(tmp_path / 'm'),
                      'single_calibrator': RULE | {'shard': 1}})


def test_rule_does_not_relax_weights(tmp_path):
    sources = two(tmp_path)
    s = json.loads((tmp_path / 'shard1' / 'summary.json').read_text())
    s['evaluations'][0]['weights_sha256'] = 'other'
    (tmp_path / 'shard1' / 'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError, match='weights'):
        merge_shards({'merge_shards': sources, 'output_dir': str(tmp_path / 'm'), 'single_calibrator': RULE})


def test_files_recorded_under_another_host_root_are_read_from_the_shard_folder(tmp_path):
    sources = two(tmp_path, RULE)
    s = json.loads((tmp_path / 'shard1' / 'summary.json').read_text())
    for d in s['evaluations'][0]['splits']['test'].values():
        if isinstance(d, dict) and 'path' in d:
            d['path'] = d['path'].replace(str(tmp_path), '/other/host/storage')
    (tmp_path / 'shard1' / 'summary.json').write_text(json.dumps(s))
    merged = merge_shards({'merge_shards': sources, 'output_dir': str(tmp_path / 'm')})
    assert merged['evaluations'][0]['splits']['test']['metrics']['text']['n'] == 3
    write_jsonl(tmp_path / 'shard1' / 'step_0000008' / 'test.scored.jsonl', [])  # content still checked
    with pytest.raises(ValueError, match='changed after'):
        merge_shards({'merge_shards': sources, 'output_dir': str(tmp_path / 'm2')})
