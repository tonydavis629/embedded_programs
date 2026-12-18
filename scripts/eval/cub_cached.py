"""Evaluate one prescribed CUB exposure using audited, frozen image features.

This reuses the training evaluator and gates test evaluation on a label-free replay
of archived development predictions. It does not train or select by test outcomes.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from embedded_programs.cub.readout import load_reader
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.paired_analysis import paired_summary
from scripts.controls.cub_frozen_reader import evaluate, predict


def verified(entry):
    path = Path(entry['path'])
    if file_digest(path) != entry['sha256']:
        raise ValueError(f'changed source: {path}')
    return path


def run(cfg):
    began = time.monotonic()
    out = Path(cfg['output_dir'])
    if (out / 'run.json').exists():
        raise ValueError('preserve earlier evaluations; use a new output directory')
    torch.set_num_threads(cfg['cpu_threads'])
    source = json.loads(verified(cfg['training_summary']).read_text())
    training = source['config']
    matches = [c for c in source['checkpoints'] if c['presentations'] == cfg['data_presentations']]
    if len(matches) != 1:
        raise ValueError('exact exposure checkpoint missing or ambiguous')
    checkpoint = matches[0]
    verified(checkpoint)
    manifest = json.loads(verified({'path': training['manifest'], 'sha256': source['manifest_sha256']}).read_text())
    features = json.loads(verified({'path': training['feature_summary'], 'sha256': source['feature_summary_sha256']}).read_text())
    for entry in cfg['database_identity']:
        verified(entry)
    caches, pools = {}, {}
    for split in ('validation', 'test'):
        verified(manifest['splits'][split]['inputs'])
        pools[split] = load_inputs(manifest, split)
        caches[split] = torch.load(verified(features['features'][split]), map_location='cpu', mmap=True, weights_only=True)
        if set(caches[split]) != {'hidden', 'mask', 'image_ids'}:
            raise ValueError('image features must contain inputs only')
        if caches[split]['image_ids'].tolist() != [r['input']['image_id'] for r in pools[split]]:
            raise ValueError('feature order differs from the public image pool')
    evaluation = training | {'device': cfg['device'], 'eval_batch': cfg['eval_batch']}
    reader = load_reader(checkpoint['path'], database_root=training['database_root'],
        hidden_size=caches['validation']['hidden'].shape[-1], device=cfg['device'])
    state = {'config': cfg, 'status': 'evaluating', 'checkpoint': checkpoint,
        'supervision': source['supervision'], 'base_identity': source['base_identity'],
        'training_summary': cfg['training_summary'],
        'selection': 'exact prescribed exposure; no score-based checkpoint choice',
        'source_sha256': {str(p): file_digest(p) for p in [Path(__file__),
            Path('scripts/controls/cub_frozen_reader.py'),
            Path('embedded_programs/cub/readout.py'),
            Path('embedded_programs/cub/reader.py'),
            Path('embedded_programs/cub/program.py')]},
        'cost_scope': 'CPU cached-feature evaluation only; excludes original image extraction and training.'}
    dump(out / 'run.json', state)
    archived = Path(training['output_dir']) / f"epoch_{checkpoint['epoch']:03d}/validation.predictions.jsonl"
    expected = next(h for h in source['history'] if h['epoch'] == checkpoint['epoch'])['validation']['predictions']
    verified(expected)
    replay = compare_replay(read_jsonl(archived), predict(reader, caches['validation'], pools['validation'], cfg=evaluation))
    state['development_replay'] = replay | {'original_sha256': file_digest(archived)}
    dump(out / 'development_replay.json', state['development_replay'])
    if replay['changed_answers'] or replay['max_absolute_confidence_change'] > 1e-3:
        raise ValueError('development replay changed; do not proceed to test scoring')
    for split in ('validation', 'test'):
        state[split] = evaluate(reader, caches[split], pools[split], cfg=evaluation,
            manifest=manifest, split=split, directory=out)
    development = read_jsonl(out / 'validation.scored.jsonl')
    heldout = read_jsonl(out / 'test.scored.jsonl')
    fits, calibrated = {}, []
    for mode in ('soft', 'commit'):
        fits[mode] = fit_calibrator([r for r in development if r['readout'] == mode],
            split='validation', ridge=cfg['calibration_ridge'])
        calibrated += apply_calibrator([r for r in heldout if r['readout'] == mode], fits[mode])
    state['calibrators'] = fits
    state['calibrated_test'] = write_jsonl(out / 'test.calibrated.scored.jsonl', calibrated)
    for name, rows in [('raw', heldout), ('calibrated', calibrated)]:
        state[name] = paired_summary({str(training['seed']): rows}, n_boot=cfg['n_boot'], bootstrap_seed=0)
    verified(checkpoint)
    state.update(status='complete', wall_seconds=time.monotonic() - began)
    dump(out / 'summary.json', state)
    dump(out / 'run.json', state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        run(config)
    except BaseException as error:
        dump(Path(config['output_dir']) / 'failure.json', {'config': config,
            'error': str(error), 'type': type(error).__name__, 'wall_seconds': time.monotonic() - began})
        raise
