"""Published contrasts must pair all retained questions and preserve missing arms."""
import copy
import json

import pytest


def fixture_records():
    records = []
    outcomes = {'SPACE': {'soft': [True, False, True], 'commit': [False, False, True]},
                'SFT': {'text': [True, True, True]}, 'GRPO': {'text': [False, False, False]}}
    for method, modes in outcomes.items():
        rows = [{'id': str(i), 'group': str(i // 2), 'readout': mode,
                 'pred': 'answer' if method != 'GRPO' else None,
                 'conf': .6 if method != 'GRPO' else 0., 'correct': value, 'truncated': False}
                for mode, values in modes.items() for i, value in enumerate(values)]
        records.append({'config': {'task': 'sat', 'backbone': 'qwen', 'method': method, 'seed': 3},
            'presentations': 7, 'pool': {'train': 'same'}, 'base': 'same',
            'outputs': {'test': {'raw': rows, 'calibrated': [r | {'conf': r['conf'] / 2} for r in rows]}}})
    return records


def test_every_available_method_pair_keeps_invalid_outputs_and_clusters():
    from scripts.results.one_pass_table import cohort_analysis
    records = fixture_records()
    before = copy.deepcopy(records)
    result = cohort_analysis(records, presentations=7, seed=3, n_boot=50, bootstrap_seed=0)
    assert result['complete']
    for confidence in ('raw', 'calibrated'):
        assert len(result['contrasts'][confidence]) == 6
        contrast = result['contrasts'][confidence]['soft_minus_GRPO']
        assert contrast['n'] == 3 and contrast['n_groups'] == 2
        assert contrast['delta_ci']['mean'] == pytest.approx(2 / 3)
        assert contrast['mean']['GRPO']['acc'] == 0
    assert records == before


def test_partial_cohort_publishes_only_available_pairs():
    from scripts.results.one_pass_table import cohort_analysis
    result = cohort_analysis(fixture_records()[:1], presentations=7, seed=3, n_boot=50, bootstrap_seed=0)
    assert not result['complete']
    assert set(result['contrasts']['raw']) == {'soft_minus_commit'}


def test_publisher_keeps_id_and_ood_separate_and_fills_finished_grpo():
    from scripts.results.one_pass_table import metric_rows, render
    record = fixture_records()[-1]
    record.update(evaluation={}, checkpoint={}, supervision={})
    record['config']['task'] = 'superclevr'
    record['outputs']['test_big'] = record['outputs']['test']
    record['outputs']['test'] = {
        mode: [r | {'correct': True} for r in rows]
        for mode, rows in record['outputs']['test_big'].items()}
    cohort = {'task': 'superclevr', 'backbone': 'qwen',
              'splits': {'ID': 'test', 'OOD': 'test_big'}}
    before = copy.deepcopy(record)
    text = render([cohort], metric_rows(cohort, record))
    # GRPO is the only arm with a value in each column, so it wins over nothing and is not bold.
    assert r'\newcommand{\onePassSuperclevrQwenGrpoIDAcc}{1.000}' in text
    assert r'\newcommand{\onePassSuperclevrQwenGrpoOODAcc}{0.000}' in text
    assert r'\newcommand{\onePassSuperclevrQwenSftOODAcc}{\texttt{TODO}}' in text
    assert record == before


def test_gsm_macro_names_are_valid_tex_and_unfinished_stays_todo():
    from scripts.results.one_pass_table import render
    text = render([{'task': 'gsm8k', 'backbone': 'qwen'}], [])
    assert r'\newcommand{\onePassGsmQwenGrpoAcc}{\texttt{TODO}}' in text
    assert 'Gsm8K' not in text


@pytest.mark.parametrize('changed', ['presentations', 'pool', 'base', 'seed', 'missing_question'])
def test_unmatched_evidence_cannot_produce_a_contrast(changed):
    from scripts.results.one_pass_table import cohort_analysis
    records = fixture_records()
    if changed == 'seed':
        records[-1]['config']['seed'] = 4
    elif changed == 'missing_question':
        records[-1]['outputs']['test']['raw'].pop()
    else:
        records[-1][changed] = 'changed'
    with pytest.raises(ValueError):
        cohort_analysis(records, presentations=7, seed=3, n_boot=50, bootstrap_seed=0)


def test_cached_cub_uses_exact_epoch_and_verifies_every_training_permutation(tmp_path, monkeypatch):
    import scripts.results.one_pass_table as publisher
    from embedded_programs.evaluation.paper_study.data import file_digest, digest

    def save(name, value):
        p = tmp_path / name
        p.write_text(json.dumps(value))
        return {'path': str(p), 'sha256': file_digest(p)}

    weights = save('weights.json', {})
    manifest = save('manifest.json', {'splits': {'test': {
        'inputs': {'sha256': 'public'}, 'answers': {'sha256': 'labels'}, 'n': 3}}})
    checkpoint = weights | {'epoch': 2, 'presentations': 4}
    training = save('training.json', {
        'status': 'complete', 'config': {'manifest': manifest['path'], 'epochs': 2, 'seed': 3},
        'manifest_sha256': manifest['sha256'], 'best_checkpoint': weights | {'epoch': 1, 'presentations': 2},
        'checkpoints': [checkpoint], 'supervision': {'program_supervised': False},
        'base_identity': {'status': 'verified', 'content_sha256': 'base'},
        'history': [{'epoch': 1, 'ordered_image_ids_sha256': digest(['a', 'b'])},
                    {'epoch': 2, 'ordered_image_ids_sha256': digest(['b', 'a'])}]})
    evaluation = save('evaluation.json', {'status': 'complete', 'training_summary': training,
        'checkpoint': checkpoint, 'validation': {}, 'test': {}, 'calibrators': {}, 'calibrated_test': {}})
    order = save('order.json', {'epochs': [[0, 1], [1, 0]]})
    cohort = {'space_summary': evaluation['path'], 'order': order, 'backbone': 'gemma'}
    monkeypatch.setattr(publisher, 'load_inputs', lambda *_: [{'id': 'a'}, {'id': 'b'}])
    monkeypatch.setattr(publisher, 'cub_outputs', lambda _: (fixture_records()[0]['outputs']['test'], []))
    record = publisher.cached_cub_record(cohort | {'presentations': 4})
    assert record['presentations'] == 4 and record['checkpoint']['epoch'] == 2
    assert record['evaluation']['path'] == evaluation['path']
    with pytest.raises(ValueError, match='exposure'):
        publisher.cached_cub_record(cohort | {'presentations': 2})
    cohort['order'] = save('wrong_order.json', {'epochs': [[0, 1], [0, 1]]})
    with pytest.raises(ValueError, match='order'):
        publisher.cached_cub_record(cohort | {'presentations': 4})
