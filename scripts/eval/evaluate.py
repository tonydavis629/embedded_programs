"""Evaluate frozen study budget curves and fit confidence on development outcomes only."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.base_identity import require_same_content, verify_config as verify_base_config
from embedded_programs.evaluation.checkpoints import (
    clock_mark_schedule, compare_replay, cross_host_allowance, evaluation_pool, evaluation_schedule, fixed_data_schedule,
    fixed_training_clock_schedule, load_study)
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump, evaluate, source_hashes, summarize, synchronize
from embedded_programs.evaluation.inference import profile_readouts
from embedded_programs.evaluation.paper_study.protocol import supervision_record


def run(cfg):
    if 'merge_shards' in cfg:
        from embedded_programs.evaluation.shards import merge_shards
        return merge_shards(cfg)
    # CUB's frozen-feature reader archives exact epochs in its original format.
    # Reuse its audited evaluator rather than rebuilding or retraining that reader.
    if 'training_summary' in cfg:
        from scripts.eval.cub_cached import run as evaluate_cached_cub
        return evaluate_cached_cub(cfg)
    out = Path(cfg['output_dir'])
    if (out / 'run.json').exists():
        raise ValueError('evaluation already recorded; preserve it and use a new timestamp for any retry')
    started = time.monotonic()
    target = str(Path(cfg['run_dir']).resolve())
    data_view = 'data_presentations' in cfg
    clock_view = 'training_clock_budget' in cfg or 'clock_mark' in cfg
    if data_view and clock_view:
        raise ValueError('choose one fixed data or training-clock view per evaluation')
    fixed_view = data_view or clock_view
    study = load_study([target] if fixed_view else cfg['comparison_runs'], allow_unfinished=fixed_view)
    source = next(r for r in study if r['directory'] == target)
    if 'clock_mark' in cfg:
        plan = clock_mark_schedule(source, cfg['clock_mark'])
    elif clock_view:
        budget = cfg['training_clock_budget']
        if file_digest(budget['path']) != budget['sha256']:
            raise ValueError('frozen training-clock budget specification changed')
        plan = fixed_training_clock_schedule(source, json.loads(Path(budget['path']).read_text()))
    else:
        plan = fixed_data_schedule(source, cfg['data_presentations']) if data_view else evaluation_schedule(study, target)
    training = source['config']
    evaluation = training | {'device': cfg['device']}
    # Evaluation batching also applies when native_tool is inherited from training.
    evaluation.update({k: cfg[k] for k in ('inference_gen_batch', 'eval_batch') if k in cfg})
    if 'constrain_arguments' in cfg:
        if training['task'] != 'cub' or training['method'] not in ('SFT', 'GRPO'):
            raise ValueError('public numeric inference constraints are declared only for CUB text methods')
        evaluation['constrain_arguments'] = bool(cfg['constrain_arguments'])
    if 'native_tool' in cfg:
        # Native chat-template tool calls replace the text grammar for the text methods only.
        if training['method'] not in ('SFT', 'GRPO'):
            raise ValueError('native tool calls are declared only for text methods')
        evaluation['native_tool'] = cfg['native_tool']
    if 'backbone' in cfg:
        # A zero-shot image run may borrow another backbone's pool and untrained step-0 adapter.
        if 'native_tool' not in cfg or cfg.get('data_presentations') != 0:
            raise ValueError('a backbone override is declared only for zero-shot native tool calls')
        evaluation['backbone'] = cfg['backbone']
    changed_decoding = evaluation.get('constrain_arguments', False) != training.get('constrain_arguments', False)
    # A declared batching change: the training run's own development pass used other batch sizes,
    # and some backbones (Gemma) do not generate batch-invariantly, so that pass is recorded as a
    # prior-protocol comparison and the whole development pass must repeat exactly instead.
    batching_change = cfg.get('declared_batching_change')
    if batching_change:
        declared = batching_change['training_batching']
        if any(training.get(k) != v for k, v in declared.items()):
            raise ValueError('declared training batching differs from the training config')
        if all(evaluation.get(k) == v for k, v in declared.items()):
            raise ValueError('a declared batching change needs evaluation batching that differs from training')
    prior_protocol = changed_decoding or bool(batching_change)
    host_identity = None
    if cfg.get('base_identity'):
        # A declared zero-shot backbone override evaluates another base model on purpose.
        host_identity = (require_same_content(training['base_identity'], cfg['base_identity'])
                         if training.get('base_identity') and 'backbone' not in cfg else None)
        evaluation['base_identity'] = cfg['base_identity']
    supervision = supervision_record(training)
    manifest = source['manifest']
    modes = ('soft', 'commit') if training['method'] == 'SPACE' else ('text',)
    current_sources = source_hashes(training['task']) | {str(Path(__file__).resolve()): file_digest(Path(__file__))}
    old_sources = source['summary']['source_hashes']
    state = {'config': cfg, 'training_config': training, 'supervision': supervision, 'schedule': plan,
        'status': 'loading', 'training_updates': 0, 'source_hashes': current_sources, 'host_base_identity': host_identity,
        'training_source_hashes': old_sources,
        'changed_training_source_files': [p for p, h in old_sources.items() if current_sources.get(p) != h],
        'training_summary_sha256': (file_digest(Path(target) / 'summary.json')
                                   if (Path(target) / 'summary.json').exists() else None),
        'training_source_record': source['summary'],
        'training_record': {'path': source['record_path'], 'sha256': source['record_sha256']},
        'comparison_record_sha256': {r['directory']: {name: file_digest(Path(r['directory']) / name)
            for name in (Path(r['record_path']).name, 'accounting.json')} for r in study}, 'evaluations': []}
    state['evaluation_batching'] = {k: evaluation[k] for k in ('eval_batch', 'inference_gen_batch') if k in evaluation}
    state['inference_protocol_change'] = ({'constrain_arguments': evaluation['constrain_arguments'],
        'scope': 'Public category ranges and numeric call syntax only. Training weights and exposure unchanged; confidence uses the constrained policy.'}
        if changed_decoding else None)
    if batching_change:
        state['inference_protocol_change'] = (state['inference_protocol_change'] or {}) | {
            'declared_batching_change': batching_change | {'evaluation_batching': state['evaluation_batching']}}
    # Freeze the entire schedule before producing any new test outcomes.
    dump(out / 'run.json', state)
    torch.set_num_threads(cfg['cpu_threads'])
    if cfg.get('gpu_memory_fraction'):
        torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_fraction'], cfg['device'])
    torch.manual_seed(training['seed'])
    random.seed(training['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    began = time.monotonic()
    base_before = verify_base_config(evaluation)
    backend = build_backend(evaluation)
    state['base_checkpoint'] = verify_base_config(evaluation) | {'stage': 'evaluation',
        'before_loading_checked_at': base_before.get('checked_at'),
        'training_initialization_identity': source['summary'].get('base_checkpoint', {'status': 'not_recorded'})}
    synchronize(cfg['device'])
    state.update(initialization_seconds=time.monotonic() - began, parameters=backend.parameter_counts(),
                 backend=backend.runtime_metadata())
    # Reuse the same development allowance used by every training method. These extra
    # evaluations fit confidence only; they never revise the already frozen selection.
    development = sorted(load_inputs(manifest, 'validation'), key=lambda r: digest(r['id']))[:cfg.get('preview_development_limit', training['validation_limit'])]
    tests = {s: evaluation_pool(load_inputs(manifest, s), cfg) for s in manifest['splits']
             if s.startswith('test') and s in cfg.get('test_splits', manifest['splits'])}
    paths = list(dict.fromkeys(v['checkpoint']['path'] for v in plan['views']))
    for path in paths:
        checkpoint = next(v['checkpoint'] for v in plan['views'] if v['checkpoint']['path'] == path)
        metadata = json.loads((Path(path) / 'metadata.json').read_text())
        actual = metadata['budget']
        if (actual['examples'] != checkpoint['examples'] or metadata['step'] != checkpoint['step']
                or abs(actual['seconds'] + actual['initial_seconds'] - checkpoint['seconds']) > 1e-6):
            raise ValueError('checkpoint metadata differs from the frozen accounting ledger')
        weights_hash = file_digest(Path(path) / 'trainable.pt')
        directory = out / f"step_{checkpoint['step']:07d}"
        state.update(status='evaluating', active_checkpoint=path)
        dump(out / 'run.json', state)
        began = time.monotonic()
        backend.restore(path)
        synchronize(cfg['device'])
        entry = {'checkpoint': checkpoint, 'weights_sha256': weights_hash,
            'restore_seconds': time.monotonic() - began,
            'views': [v['name'] for v in plan['views'] if v['checkpoint']['path'] == path], 'splits': {}}
        evaluate(backend, development, cfg=evaluation, manifest=manifest, split='validation',
                 directory=directory, supervision=supervision)
        original_predictions = Path(path) / 'validation.predictions.jsonl'
        if original_predictions.exists():
            replay = compare_replay(read_jsonl(original_predictions), read_jsonl(directory / 'validation.predictions.jsonl'))
            key = 'prior_protocol_development_comparison' if prior_protocol else 'development_replay'
            entry[key] = replay | {'original_sha256': file_digest(original_predictions)}
            try:
                if not prior_protocol:
                    entry[key] |= cross_host_allowance(replay, cfg.get('cross_host_replay_tolerance'),
                                                       host_identity, state['changed_training_source_files'],
                                                       cfg.get('replay_tolerance_reason'))
            finally:
                # A refused replay is evidence; write the comparison before raising.
                dump(directory / f'{key}.json', entry[key])
        if prior_protocol:
            # Prior outputs are not a reproducibility reference for a deliberately changed decoder
            # or batching. Repeat public inputs under this protocol: the first 16 for a changed
            # decoder, the whole development pass (same batches) for a declared batching change.
            public = development if batching_change else development[:16]
            repeated = []
            for offset in range(0, len(public), evaluation['eval_batch']):
                repeated.extend(backend.predict(public[offset:offset + evaluation['eval_batch']]))
            ids = {r['id'] for r in public}
            frozen = [r for r in read_jsonl(directory / 'validation.predictions.jsonl') if r['id'] in ids]
            replay = compare_replay(frozen, repeated)
            entry['development_replay'] = replay | {'reference': (
                'fresh full development repeat under the declared evaluation batching' if batching_change
                else 'fresh public-input repeat under the same constrained decoder')}
            dump(directory / 'development_replay.json', entry['development_replay'])
            if replay['changed_answers'] or replay['max_absolute_confidence_change'] > 1e-3:
                raise ValueError('development predictions changed on public-input repeat under the declared protocol'
                                 if batching_change else 'constrained decoder predictions changed on public-input repeat')
        dev = read_jsonl(directory / 'validation.scored.jsonl')
        if {r['readout'] for r in dev} != set(modes):
            raise ValueError('missing or unexpected development readout')
        fitted = {mode: fit_calibrator([r for r in dev if r['readout'] == mode], split='validation',
                                      ridge=cfg['calibration_ridge']) for mode in modes}
        entry['calibrators'] = fitted
        entry['development_scored'] = {'path': str(directory / 'validation.scored.jsonl'),
                                      'sha256': file_digest(directory / 'validation.scored.jsonl')}
        for split, rows in tests.items():
            result = evaluate(backend, rows, cfg=evaluation, manifest=manifest, split=split,
                              directory=directory, supervision=supervision)
            scored = read_jsonl(directory / f'{split}.scored.jsonl')
            if {r['readout'] for r in scored} != set(modes):
                raise ValueError('missing or unexpected test readout')
            calibrated = []
            for mode in modes:
                calibrated.extend(apply_calibrator([r for r in scored if r['readout'] == mode], fitted[mode]))
            result['calibrated_metrics'] = summarize(calibrated)
            result['calibrated_scored'] = write_jsonl(directory / f'{split}.calibrated.scored.jsonl', calibrated)
            result['raw_scored'] = {'path': str(directory / f'{split}.scored.jsonl'),
                                   'sha256': file_digest(directory / f'{split}.scored.jsonl')}
            if cfg.get('inference_profile') and 'compute_100' in entry['views']:
                # Only the final development-selected checkpoint needs a deployment
                # profile; profiling does not revisit checkpoint selection.
                result['inference_profile'] = profile_readouts(backend, rows,
                    read_jsonl(directory / f'{split}.predictions.jsonl'), cfg=cfg['inference_profile'],
                    directory=directory / f'{split}.inference')
                if training['task'] == 'superclevr':
                    result['inference_profile']['input_scope'] = 'Uses frozen cached listings/features; upstream construction is separately charged. See fresh_input_inference_profile for regenerated image-to-answer inference.'
                dump(directory / f'{split}.inference.json', result['inference_profile'])
            entry['splits'][split] = result
        if cfg.get('inference_profile') and 'compute_100' in entry['views'] and training['task'] == 'superclevr':
            # Finish all cached profiles before loading the extra frozen model;
            # otherwise later cached memory measurements include an unused model.
            from embedded_programs.superclevr.inference import load_fresh_inference
            fresh_backend, entry['fresh_inference_setup'] = load_fresh_inference(backend)
            for split, rows in tests.items():
                fresh = profile_readouts(fresh_backend, rows,
                    read_jsonl(directory / f'{split}.predictions.jsonl'), cfg=cfg['inference_profile'],
                    directory=directory / f'{split}.fresh_inference')
                fresh['input_scope'] = entry['fresh_inference_setup']
                entry['splits'][split]['fresh_input_inference_profile'] = fresh
                dump(directory / f'{split}.fresh_inference.json', fresh)
            del fresh_backend
            if torch.device(cfg['device']).type == 'cuda':
                torch.cuda.empty_cache()
        if file_digest(Path(path) / 'trainable.pt') != weights_hash:
            raise ValueError('checkpoint changed during evaluation')
        state['evaluations'].append(entry)
        dump(directory / 'evaluation.json', entry)
        dump(out / 'run.json', state)
        print(json.dumps({'checkpoint': path, 'views': entry['views'], 'status': 'evaluated'}), flush=True)
    state.update(status='complete', active_checkpoint=None, wall_seconds=time.monotonic() - started,
        confidence_calibration='same monotone two-parameter map and ridge, fitted on development only; answers unchanged',
        inference_cost_scope='Reported split seconds include all returned readouts, scoring and export. When configured, final-checkpoint standalone profiles measure one requested readout at a time on common public IDs/batch sizes; text confidence scoring is separate. Batch-dependent prediction changes are reported explicitly.',
        checkpoint_source_scope='Exact weight files are hashed; current evaluator sources and any changes since training are recorded separately.')
    dump(out / 'summary.json', state)
    dump(out / 'run.json', state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        run(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'error': str(error),
            'type': type(error).__name__, 'wall_seconds': time.monotonic() - began})
        raise
