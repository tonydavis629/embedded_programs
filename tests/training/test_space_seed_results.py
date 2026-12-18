"""Behavior of the fixed-exposure, three-seed SPACE appendix export."""
import hashlib
import json

import pytest

from scripts.controls.seeds import (
    aggregate_cell, seed_metrics, render, audit_recipe, check_evaluation_recipe,
    check_published_reference, check_recorded_training, check_training_stop)


def outcomes(correct, *, length=4):
    return [{'id': str(i), 'readout': mode, 'correct': value, 'conf': .5,
             'length': length, 'pred': 'frozen', 'truncated': False}
            for mode in ('soft', 'commit') for i, value in enumerate(correct)]


def test_clutrr_uses_question_weighted_length_subsets():
    rows = outcomes([True], length=2) + outcomes([False] * 3, length=4)
    rows += outcomes([True, False], length=5)
    metrics = seed_metrics('clutrr', {'test': {'raw': rows}})
    assert metrics['ID']['soft'] == {'n': 4, 'acc': .25}
    assert metrics['OOD']['commit'] == {'n': 2, 'acc': .5}


def test_three_seeds_report_sample_std_of_seed_accuracies():
    cell = {'task': 'gsm8k', 'backbone': 'qwen', 'presentations': 8192,
            'seeds': [{'seed': s} for s in (0, 1, 2)]}
    loaded = []
    for seed, n_correct in enumerate((1, 2, 3)):
        rows = outcomes([True] * n_correct + [False] * (4 - n_correct))
        metrics = seed_metrics('gsm8k', {'development': {'raw': rows}, 'test': {'raw': rows}})
        loaded.append({'seed': seed, 'metrics': metrics})
    result = aggregate_cell(cell, loaded)
    row = next(r for r in result if r['subset'] == 'Test' and r['readout'] == 'soft')
    assert row['mean'] == .5
    assert row['std'] == .25
    assert row['n_seeds'] == 3
    assert r'0.5000 \pm 0.2500' in render(result)
    with pytest.raises(ValueError, match='three distinct'):
        aggregate_cell(cell, loaded[:2])
    with pytest.raises(ValueError, match='three distinct'):
        aggregate_cell(cell, [loaded[0], loaded[0], loaded[2]])


def test_table_preserves_small_nonzero_seed_variation():
    rows = [{'task': 'sat', 'backbone': 'gemma', 'subset': 'Test',
             'readout': mode, 'mean': .498253968, 'std': .000274929}
            for mode in ('soft', 'commit')]
    assert r'0.4983 \pm 0.0003' in render(rows)


def test_superclevr_uses_the_two_table_splits_and_raw_predictions():
    outputs = {'test_small': {'raw': outcomes([True]), 'calibrated': outcomes([False])},
               'test_big': {'raw': outcomes([False]), 'calibrated': outcomes([True])}}
    metrics = seed_metrics('superclevr', outputs)
    assert metrics['ID']['soft']['acc'] == 1.
    assert metrics['OOD']['soft']['acc'] == 0.


def test_seed_recipe_rejects_hyperparameter_changes(tmp_path):
    source = tmp_path / 'source.json'
    source.write_text(json.dumps({'seed': 0, 'output_dir': 'original', 'device': 'cuda:0',
                                 'learning_rate': .001, 'cap_seconds': 21600}))
    target = tmp_path / 'seed.json'
    cfg = json.loads(source.read_text()) | {'seed': 1, 'output_dir': 'new',
        'device': 'cuda:2', 'stop_after_presentations': 32768}
    target.write_text(json.dumps(cfg))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    cell = {'source_training_config': str(source), 'source_training_sha256': sha(source),
            'task': 'clutrr', 'presentations': 32768}
    seed = {'seed': 1, 'training_config': str(target), 'training_config_sha256': sha(target),
            'training_dir': 'new'}
    audit_recipe(cell, seed)
    cfg['learning_rate'] = .002
    target.write_text(json.dumps(cfg))
    seed['training_config_sha256'] = sha(target)
    with pytest.raises(ValueError, match='recipe changed'):
        audit_recipe(cell, seed)


def test_evaluation_cannot_change_the_table_batch_or_sample_count():
    source = {'run_dir': 's0', 'output_dir': 'e0', 'device': 'cuda:0',
              'eval_batch': 4, 'calibration_ridge': .0001, 'data_presentations': 8192}
    evaluation = source | {'run_dir': 's1', 'output_dir': 'e1', 'device': 'cuda:2'}
    check_evaluation_recipe(source, evaluation, 8192)
    with pytest.raises(ValueError, match='evaluation recipe changed'):
        check_evaluation_recipe(source, evaluation | {'eval_batch': 8}, 8192)
    with pytest.raises(ValueError, match='evaluation recipe changed'):
        check_evaluation_recipe(source, evaluation | {'test_limit': 128}, 8192)
    with pytest.raises(ValueError, match='Table 1 exposure'):
        check_evaluation_recipe(source, evaluation | {'data_presentations': 4096}, 8192)


def test_original_seed_must_reproduce_the_published_table(tmp_path):
    macros = tmp_path / 'frozen_table.tex'
    macros.write_text(r'\newcommand{\onePassSatQwenSoftAcc}{\textbf{0.498}}')
    cell = {'published_reference': {
        'path': str(macros), 'sha256': hashlib.sha256(macros.read_bytes()).hexdigest(),
        'macros': {'Test': {'soft': 'onePassSatQwenSoftAcc'}}}}
    check_published_reference(cell, {'Test': {'soft': {'acc': .498095238}}})
    with pytest.raises(ValueError, match='published Table 1'):
        check_published_reference(cell, {'Test': {'soft': {'acc': .862}}})


def test_actual_training_must_match_the_pinned_recipe():
    config = {'seed': 1, 'learning_rate': .001, 'output_dir': 'new'}
    recorded = config | {'resume': False, 'config_path': 'seed.json'}
    check_recorded_training(config, recorded)
    with pytest.raises(ValueError, match='recorded training recipe'):
        check_recorded_training(config, recorded | {'learning_rate': .01})


def test_new_training_must_end_at_the_table_mark():
    check_training_stop({'budget': {'examples': 3200}}, 3200)
    with pytest.raises(ValueError, match='training ended'):
        check_training_stop({'budget': {'examples': 4000}}, 3200)
