"""Budget curves select frozen weights without consulting any test outcomes."""
import copy
import json
from pathlib import Path

import pytest
import torch

from embedded_programs.evaluation.paper_study.data import write_task


def records():
    result = []
    for method in ('SPACE', 'GRPO', 'SFT'):
        checkpoints = [{'path': f'{method}/{n}', 'examples': n, 'seconds': n / 4, 'step': n}
                       for n in (0, 2, 4, 8)]
        selection = [{'mark': f'compute_{p}', 'path': f'{method}/{n}', 'step': n,
                      'seconds': n / 4, 'validation_acc': acc}
                     for p, n, acc in ((25, 2, .7), (50, 4, .8), (75, 8, .6), (100, 8, .6))]
        result.append({'directory': method, 'config': {'task': 'clutrr', 'backbone': 'qwen', 'seed': 0,
            'method': method, 'cap_seconds': 8, 'data_marks': [2, 4, 8], 'validation_limit': 2},
            'pool': {'train': 'common', 'validation': 'dev', 'test': 'test'},
            'accounting': {'checkpoints': checkpoints, 'selection': selection}})
    return result


def test_compute_curve_uses_best_development_checkpoint_available_by_each_ceiling():
    from embedded_programs.evaluation.checkpoints import evaluation_schedule
    study = records()
    schedule = evaluation_schedule(study, 'SPACE')
    compute = {r['name']: r for r in schedule['views'] if r['kind'] == 'compute'}
    assert compute['compute_25']['checkpoint']['examples'] == 2
    assert compute['compute_50']['checkpoint']['examples'] == 4
    assert compute['compute_100']['checkpoint']['examples'] == 4
    # A later checkpoint's superior test score is intentionally not a selection input.
    study[0]['accounting']['selection'][0]['seconds'] = 2.1
    with pytest.raises(ValueError, match='ceiling'):
        evaluation_schedule(study, 'SPACE')


def test_data_curve_uses_only_exact_common_presentations_and_discloses_failed_exposures():
    from embedded_programs.evaluation.checkpoints import evaluation_schedule
    study = records()
    study[1]['accounting']['checkpoints'] = study[1]['accounting']['checkpoints'][:-1]
    study[1]['accounting']['selection'][2:] = [copy.deepcopy(study[1]['accounting']['selection'][1]) for _ in range(2)]
    for entry, p in zip(study[1]['accounting']['selection'][2:], (75, 100)):
        entry['mark'] = f'compute_{p}'
    study[1]['config']['prior_attempts'] = [{'completed_presentations': 3, 'partial_batch_presentations': 1}]
    schedule = evaluation_schedule(study, 'GRPO')
    assert schedule['common_data_marks'] == [2, 4]
    data = [r for r in schedule['views'] if r['kind'] == 'data']
    assert [r['attempt_inclusive_presentations'] for r in data] == [6, 8]
    assert schedule['discarded_attempt_presentations']['GRPO'] == 4
    assert not schedule['attempt_inclusive_data_matched']
    study[2]['pool']['train'] = 'extra training data'
    with pytest.raises(ValueError, match='pool'):
        evaluation_schedule(study, 'SPACE')


@pytest.mark.parametrize('view', ['curves', 'fixed_training_clock', 'declared_batching_change'])
def test_evaluation_restores_weights_keeps_all_inputs_and_calibrates_without_training_labels(tmp_path, monkeypatch, view):
    from scripts.eval import evaluate as module
    source = {split: [{'id': f'{split}{i}', 'input': {'x': f'{split}{i}'},
        'metadata': {'group': f'{split}{i}', 'length': i + 2}, 'answer': 'yes', 'arguments': {}} for i in range(2)]
        for split in ('train', 'validation', 'test')}
    manifest = write_task(tmp_path / 'data', 'clutrr', source, {})
    for field in ('answers', 'arguments'):
        Path(manifest['splits']['train'][field]['path']).unlink()
    study = records()
    paths = []
    for record in study:
        directory = tmp_path / record['directory']
        directory.mkdir()
        cfg = record['config'] | {'device': 'cpu', 'eval_batch': 2, 'cpu_threads': 1,
            'manifest': str(tmp_path / 'data/clutrr/manifest.json'), 'phase': 'final',
            'supervision': {'answers': record['config']['method'] != 'SFT',
                'program': 'direct' if record['config']['method'] == 'SFT' else 'none',
                'program_sources': ['training arguments'] if record['config']['method'] == 'SFT' else [], 'inherited': []}}
        for checkpoint in record['accounting']['checkpoints']:
            path = tmp_path / checkpoint['path']
            path.mkdir()
            torch.save({'value': checkpoint['examples']}, path / 'trainable.pt')
            checkpoint['path'] = str(path)
            (path / 'metadata.json').write_text(json.dumps({'step': checkpoint['step'], 'budget': {
                'examples': checkpoint['examples'], 'seconds': checkpoint['seconds'], 'initial_seconds': 0}}))
        for selected in record['accounting']['selection']:
            selected['path'] = str(tmp_path / selected['path'])
        (directory / 'summary.json').write_text(json.dumps({'config': cfg, 'source_hashes': {}}))
        (directory / 'accounting.json').write_text(json.dumps(record['accounting']))
        paths.append(str(directory))

    class Backend:
        loaded = []
        def __init__(self, cfg):
            assert cfg['eval_batch'] == 1
            assert cfg['inference_gen_batch'] == 16
        def restore(self, directory):
            self.value = torch.load(Path(directory) / 'trainable.pt', weights_only=True)['value']
            self.loaded.append(self.value)
        def parameter_counts(self):
            return {'trainable': 1}
        def runtime_metadata(self):
            return {'test_backend': True}
        def predict(self, rows):
            assert all(set(r) == {'id', 'input', 'metadata'} for r in rows)
            return [{'id': r['id'], 'readout': mode, 'pred': 'yes' if self.value <= 4 else None,
                'conf': .8 if self.value <= 4 else 0., 'truncated': False, **r['metadata']}
                for mode in ('soft', 'commit') for r in rows]

    monkeypatch.setattr(module, 'build_backend', Backend)
    cfg = {'run_dir': paths[0], 'comparison_runs': paths, 'output_dir': str(tmp_path / 'evaluations'),
           'device': 'cpu', 'cpu_threads': 1, 'calibration_ridge': 1e-4,
           'eval_batch': 1, 'inference_gen_batch': 16}
    if view == 'fixed_training_clock':
        from embedded_programs.evaluation.paper_study.data import file_digest
        source_path = Path(paths[0]) / 'summary.json'
        source = json.loads(source_path.read_text())
        source['config']['data_marks'] = [8]
        source['budget'] = {'examples': 8, 'initial_seconds': 0., 'seconds': 2.}
        source_path.write_text(json.dumps(source))
        budget_path = tmp_path / 'clock_budget.json'
        budget_path.write_text(json.dumps({'task': 'clutrr', 'backbone': 'qwen',
            'data_presentations': 8, 'full_cost_seconds': {'SPACE': None, 'SFT': 5., 'GRPO': 1.}}))
        cfg.pop('comparison_runs')
        cfg['training_clock_budget'] = {'path': str(budget_path), 'sha256': file_digest(budget_path)}
        (Path(paths[0]) / 'history.jsonl').write_text(''.join(json.dumps({'step': n, 'seconds': n / 4, 'budget': {'seconds': n / 4, 'initial_seconds': 0}}) + '\n' for n in (2, 4, 8)))
    if view == 'declared_batching_change':
        # The training run's own development pass (training eval_batch 2) gave other answers.
        for record in study:
            for checkpoint in record['accounting']['checkpoints']:
                (Path(checkpoint['path']) / 'validation.predictions.jsonl').write_text(''.join(
                    json.dumps({'id': f'validation{i}', 'readout': mode, 'pred': 'no', 'conf': .8}) + '\n'
                    for mode in ('soft', 'commit') for i in range(2)))
        with pytest.raises(ValueError, match='development predictions changed'):
            module.run(cfg | {'output_dir': str(tmp_path / 'undeclared')})
        with pytest.raises(ValueError, match='training batching'):
            module.run(cfg | {'output_dir': str(tmp_path / 'wrong'),
                              'declared_batching_change': {'training_batching': {'eval_batch': 8}, 'reason': 'x'}})
        result = module.run(cfg | {'declared_batching_change': {'training_batching': {'eval_batch': 2}, 'reason': 'x'}})
        for entry in result['evaluations']:
            prior = entry['prior_protocol_development_comparison']
            assert prior['n'] == prior['changed_answers'] == 4  # recorded, not refused
            assert entry['development_replay']['changed_answers'] == 0
            assert entry['development_replay']['n'] == 4  # the whole development pass is repeated
        assert result['inference_protocol_change']['declared_batching_change']['training_batching'] == {'eval_batch': 2}
        return
    result = module.run(cfg)
    assert result['status'] == 'complete' and result['training_updates'] == 0
    assert sorted(Backend.loaded) == ([2, 4, 8] if view == 'curves' else [4])
    if view == 'fixed_training_clock':
        assert result['schedule']['compute_unit'] == 'training_clock_seconds'
        assert result['schedule']['views'][0]['budget_fraction_of_full_run'] == .5
        entry = result['evaluations'][0]
        assert 'data_4' in entry['views']
        assert entry['checkpoint'] in json.loads((Path(paths[0]) / 'accounting.json').read_text())['checkpoints']
    assert result['supervision']['program_supervised'] is False
    for entry in result['evaluations']:
        test = entry['splits']['test']
        frozen = [json.loads(s) for s in Path(test['predictions']['path']).read_text().splitlines()]
        calibrated = [json.loads(s) for s in Path(test['calibrated_scored']['path']).read_text().splitlines()]
        assert len(frozen) == len(calibrated) == 4
        assert [r['pred'] for r in frozen] == [r['pred'] for r in calibrated]
        assert all('answer' not in r and 'correct' not in r for r in frozen)


def test_exact_data_evaluation_never_substitutes_a_nearby_checkpoint():
    from embedded_programs.evaluation.checkpoints import fixed_data_schedule
    record = records()[0]
    record['accounting']['selection'] = []
    record['config']['prior_attempts'] = [{'completed_presentations': 3}]
    plan = fixed_data_schedule(record, 4)
    assert plan['views'][0]['attempt_inclusive_presentations'] == 7
    with pytest.raises(ValueError, match='exact data checkpoint'):
        fixed_data_schedule(record, 6)


def test_stratified_test_sample_is_proportional_and_answer_free():
    from embedded_programs.evaluation.checkpoints import stratified_sample
    rows = [{'id': f'q{i}', 'metadata': {'template': 'count' if i < 60 else 'query'}} for i in range(100)]
    sample = stratified_sample(rows, n=10, stratify='template')
    assert len(sample) == 10 and sum(r['metadata']['template'] == 'count' for r in sample) == 6
    assert sample == stratified_sample(list(reversed(rows)), n=10, stratify='template')


def test_clock_mark_evaluation_uses_the_checkpoint_saved_at_that_mark():
    from embedded_programs.evaluation.checkpoints import clock_mark_schedule
    record = records()[2]
    record['accounting']['checkpoints'][1]['marks'] = ['clock_200.22s']
    plan = clock_mark_schedule(record, 200.22)
    view = plan['views'][0]
    assert view['name'] == 'clock_200.22s' and view['kind'] == 'training_clock' and view['checkpoint']['examples'] == 2
    with pytest.raises(ValueError, match='clock mark'):
        clock_mark_schedule(record, 300)
