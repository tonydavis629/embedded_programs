"""Export final live-reader laws from hash-pinned input-only features on CPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from embedded_programs.cub.readout import load_reader
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from scripts.controls.cub_frozen_reader import predict


def fixed_checkpoint(run):
    matches = [c for c in run['checkpoints'] if c['epoch'] == 40 and c['presentations'] == 215800]
    if len(matches) != 1:
        raise ValueError('require the fixed epoch-40 / 215800-presentation checkpoint')
    return matches[0]


def check_cache(cache, rows):
    if set(cache) != {'hidden', 'mask', 'image_ids'}:
        raise ValueError('only public input features are allowed')
    if cache['image_ids'].tolist() != [r['input']['image_id'] for r in rows]:
        raise ValueError('feature order differs from public input order')


def checked(entry):
    if file_digest(entry['path']) != entry['sha256']:
        raise ValueError(f"changed artifact: {entry['path']}")
    return Path(entry['path'])


def export(cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    path = Path(cfg['run'])
    run = json.loads(path.read_text())
    checkpoint = fixed_checkpoint(run)
    checked(checkpoint)
    train = run['config']
    manifest = json.loads(Path(train['manifest']).read_text())
    if file_digest(train['manifest']) != run['manifest_sha256']:
        raise ValueError('changed public manifest')
    diagnostic = json.loads(Path(cfg['diagnostics']).read_text())
    if diagnostic['checkpoint'] != checkpoint:
        raise ValueError('feature cache belongs to a different checkpoint')
    features = {'path': cfg['features'], 'sha256': diagnostic['feature_sha256']}
    cache = torch.load(checked(features), mmap=True, map_location='cpu', weights_only=True)
    rows = load_inputs(manifest, 'test')
    check_cache(cache, rows)
    reader = load_reader(checkpoint['path'], database_root=train['database_root'],
                         hidden_size=cache['hidden'].shape[-1], device='cpu')
    predictions = predict(reader, cache, rows, cfg=train | {'device': 'cpu', 'save_distributions': True})
    original = run['fixed_evaluations']['40']
    replay = compare_replay(read_jsonl(checked(original['predictions'])), predictions)
    if replay['changed_answers'] or replay['max_absolute_confidence_change'] > 1e-3:
        raise ValueError(f'live feature replay changed predictions: {replay}')
    frozen = write_jsonl(out / 'test.predictions.jsonl', predictions)
    scored = score_frozen(frozen['path'], manifest['splits']['test']['answers']['path'],
                          task='cub', answer_support=list(range(len(predictions[0]['probs']))))
    scored_entry = write_jsonl(out / 'test.scored.jsonl', scored)
    validation = next(r['validation'] for r in run['history'] if r['epoch'] == 40)
    dev = read_jsonl(checked(validation['scored']))
    fits, mapped = {}, []
    for mode in ('soft', 'commit'):
        fits[mode] = fit_calibrator([r for r in dev if r['readout'] == mode],
                                    split='validation', ridge=train['calibration_ridge'])
        mapped += apply_calibrator([r for r in scored if r['readout'] == mode], fits[mode])
    result = {'status': 'complete', 'config': cfg, 'checkpoint': checkpoint,
        'training_summary': {'path': str(path), 'sha256': file_digest(path)},
        'features': features, 'replay': replay, 'validation': validation,
        'test': {'predictions': frozen, 'scored': scored_entry},
        'calibrators': fits, 'calibrated_test': write_jsonl(out / 'test.calibrated.scored.jsonl', mapped)}
    dump(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    export(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})
