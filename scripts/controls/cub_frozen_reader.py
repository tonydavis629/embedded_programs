"""Retrain the CUB SPACE reader with the original recipe and audited E4B features.

Every epoch is saved with its exact presentation count and the matching learned
score scale. Public-only predictions are frozen before the separate scoring boundary.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from embedded_programs.cub.readout import CubReadout
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, read_jsonl, training_labels, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump, summarize, synchronize
from embedded_programs.evaluation.paired_analysis import paired_summary
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.objectives import exact_loss, grpo_loss
from embedded_programs.cub.reader import AttributeReadHead


def train_epoch(head, tool, scale, optimizer, scheduler, hidden, mask, labels, cfg):
    """One shuffled pass including its final partial batch; labels enter only here."""
    head.train()
    order = torch.randperm(len(hidden))
    loss_sum, steps, gradient_sum, presentations = 0., 0, 0., 0
    reward_sum, degenerate_sum = 0., 0.
    objective = cfg.get('objective', 'exact')
    began = time.monotonic()
    for offset in range(0, len(order), cfg['batch_size']):
        index = order[offset:offset + cfg['batch_size']]
        h, m = hidden[index].to(cfg['device']).float(), mask[index].to(cfg['device']).float()
        y = labels[index].to(cfg['device'])
        posterior = head.posterior(h, m, cfg['temperature'])
        if objective == 'grpo':
            result = grpo_loss(posterior, tool, y, g=cfg['grpo_g'],
                               ent_coef=cfg['ent_coef'], shaped=cfg['shaped_reward'])
            reward_sum += result['reward'] * len(index)
            degenerate_sum += result['degenerate_frac'] * len(index)
        else:
            result = exact_loss(posterior, tool, y, scale=scale,
                                commit=cfg['commit_in_training'] == 'straight')
        optimizer.zero_grad(set_to_none=True)
        result['loss'].backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(result['loss'].detach()) * len(index)
        gradient_sum += float(norm)
        steps += 1
        presentations += len(index)
    synchronize(cfg['device'])
    report = {'presentations': presentations, 'updates': steps, 'loss': loss_sum / presentations,
            'gradient_norm': gradient_sum / steps, 'order': order.tolist(),
            'seconds': time.monotonic() - began}
    if objective == 'grpo':
        report.update(reward=reward_sum / presentations,
                      degenerate_fraction=degenerate_sum / presentations)
    return report


def save_checkpoint(directory, head, scale, cfg, *, epoch, presentations):
    """The scale and head must come from the same selected training step."""
    path = Path(directory) / f'epoch_{epoch:03d}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {'head': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
             'scale': scale.detach().cpu().clone(), 'args': cfg,
             'epoch': epoch, 'presentations': presentations}
    torch.save(state, path)
    return {'path': str(path.resolve()), 'sha256': file_digest(path),
            'epoch': epoch, 'presentations': presentations}


@torch.no_grad()
def predict(reader, cache, rows, *, cfg):
    """Only image states and public IDs enter inference; no answer sidecar is opened."""
    reader.eval()
    result = []
    for offset in range(0, len(rows), cfg['eval_batch']):
        chunk = rows[offset:offset + cfg['eval_batch']]
        h = cache['hidden'][offset:offset + len(chunk)].to(cfg['device'])
        m = cache['mask'][offset:offset + len(chunk)].to(cfg['device'])
        output = reader(h, m)
        for mode in ('soft', 'commit'):
            for i, (row, pred, conf) in enumerate(zip(chunk, output[mode]['pred'].tolist(), output[mode]['conf'].tolist(), strict=True)):
                result.append({'id': row['id'], **row['metadata'], 'readout': mode,
                    'pred': pred, 'conf': conf, 'truncated': False,
                    'confidence_kind': 'softmax_of_scaled_class_score'})
                if cfg.get('save_distributions'):
                    result[-1]['probs'] = output[mode]['probs'][i].tolist()
    return result


def evaluate(reader, cache, rows, *, cfg, manifest, split, directory):
    predicted = predict(reader, cache, rows, cfg=cfg)
    entry = write_jsonl(directory / f'{split}.predictions.jsonl', predicted)
    scored = score_frozen(entry['path'], manifest['splits'][split]['answers']['path'], task='cub')
    score_entry = write_jsonl(directory / f'{split}.scored.jsonl', scored)
    return {'predictions': entry, 'scored': score_entry, 'metrics': summarize(scored)}


def run(cfg):
    began = time.monotonic()
    out = Path(cfg['output_dir'])
    if (out / 'run.json').exists():
        raise ValueError('training run already exists; preserve recorded weights and costs')
    if cfg['commit_in_training'] not in ('soft', 'straight'):
        raise ValueError('commit_in_training must be soft or straight')
    objective = cfg.get('objective', 'exact')
    if objective not in ('exact', 'grpo'):
        raise ValueError('objective must be exact or grpo')
    select_mode = 'commit' if objective == 'grpo' or cfg['commit_in_training'] == 'straight' else 'soft'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads(Path(cfg['manifest']).read_text())
    features = json.loads(Path(cfg['feature_summary']).read_text())
    if features['status'] != 'complete' or features['manifest_sha256'] != file_digest(cfg['manifest']):
        raise ValueError('feature extraction has not completed for this exact image manifest')
    if features['config']['vlm'] != cfg['vlm'] or features['config']['read_layer'] != cfg['read_layer']:
        raise ValueError('feature backbone/layer differs from the declared training recipe')
    pools = {s: load_inputs(manifest, s) for s in ('train', 'validation', 'test')}
    caches = {}
    for split, rows in pools.items():
        entry = features['features'][split]
        if file_digest(entry['path']) != entry['sha256']:
            raise ValueError(f'{split} features changed')
        cache = torch.load(entry['path'], map_location='cpu', mmap=True, weights_only=True)
        if set(cache) != {'hidden', 'mask', 'image_ids'}:
            raise ValueError('feature files must contain inputs only')
        if cache['image_ids'].tolist() != [r['input']['image_id'] for r in rows]:
            raise ValueError('feature order differs from public image manifest')
        caches[split] = cache
    labels = training_labels(manifest, programs=False)
    y = torch.tensor([labels[r['id']]['answer'] for r in pools['train']])
    tool = BirdIdentifier(load_bird_db(Path(cfg['database_root'])), rule=cfg['rule']).to(cfg['device'])
    head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values, value_mask=tool.value_mask,
        hidden=caches['train']['hidden'].shape[-1], dim=cfg['dim'], n_layers=cfg['layers']).to(cfg['device'])
    h, m = caches['train']['hidden'], caches['train']['mask']
    with torch.no_grad():
        scores = tool(head.posterior(h[:cfg['batch_size']].to(cfg['device']).float(),
                      m[:cfg['batch_size']].to(cfg['device']).float(), cfg['temperature']))
        scale = torch.nn.Parameter(1. / scores.std().clamp(min=1e-6))
    optimizer = torch.optim.AdamW([{'params': head.parameters()}, {'params': [scale], 'lr': .01}],
                                 lr=cfg['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[cfg['lr'], .01],
        total_steps=cfg['epochs'] * math.ceil(len(h) / cfg['batch_size']), pct_start=.1)
    state = {'config': cfg, 'status': 'training', 'supervision': cfg['supervision'],
        'feature_summary_sha256': file_digest(cfg['feature_summary']),
        'manifest_sha256': file_digest(cfg['manifest']), 'base_identity': features['base_identity'],
        'preprocessing_seconds': features['wall_seconds'], 'load_seconds': time.monotonic() - began,
        'training_seconds': 0., 'evaluation_seconds': 0., 'checkpoint_seconds': 0.,
        'presentations': 0, 'updates': 0, 'history': [], 'checkpoints': [],
        'source_sha256': {str(p): file_digest(p) for p in [Path(__file__),
            Path('embedded_programs/cub/reader.py'), Path('embedded_programs/cub/objectives.py'),
            Path('embedded_programs/cub/program.py')]},
        'selection': f'best development {select_mode} accuracy, head and scale from the same epoch',
        'scope': cfg.get('scope', 'E4B 40-epoch CUB paired-reader experiment')}
    dump(out / 'run.json', state)
    best = -1.
    for epoch in range(1, cfg['epochs'] + 1):
        trained = train_epoch(head, tool, scale, optimizer, scheduler, h, m, y, cfg)
        order = trained.pop('order')
        trained['ordered_image_ids_sha256'] = digest([pools['train'][i]['id'] for i in order])
        state['presentations'] += trained['presentations']
        state['updates'] += trained['updates']
        state['training_seconds'] += trained['seconds']
        start = time.monotonic()
        checkpoint = save_checkpoint(out / 'checkpoints', head, scale, cfg, epoch=epoch,
                                     presentations=state['presentations'])
        state['checkpoint_seconds'] += time.monotonic() - start
        state['checkpoints'].append(checkpoint)
        start = time.monotonic()
        reader = CubReadout(head, tool, scale, temperature=cfg['temperature'])
        validation = evaluate(reader, caches['validation'], pools['validation'], cfg=cfg,
            manifest=manifest, split='validation', directory=out / f'epoch_{epoch:03d}')
        state['evaluation_seconds'] += time.monotonic() - start
        item = {'epoch': epoch, **trained, 'validation': validation}
        state['history'].append(item)
        accuracy = validation['metrics'][select_mode]['acc']
        if accuracy > best:
            best = accuracy
            state['best_checkpoint'] = checkpoint
            state['best_development'] = validation
        dump(out / 'run.json', state)
        print(json.dumps({'epoch': epoch, 'presentations': state['presentations'],
            'loss': trained['loss'], 'gradient_norm': trained['gradient_norm'],
            'validation': validation['metrics']}), flush=True)
    chosen = torch.load(state['best_checkpoint']['path'], map_location=cfg['device'], weights_only=True)
    head.load_state_dict(chosen['head'])
    reader = CubReadout(head, tool, chosen['scale'], temperature=cfg['temperature'])
    start = time.monotonic()
    state['test'] = evaluate(reader, caches['test'], pools['test'], cfg=cfg, manifest=manifest,
                              split='test', directory=out / 'selected')
    development = read_jsonl(state['best_development']['scored']['path'])
    heldout = read_jsonl(state['test']['scored']['path'])
    fits, calibrated = {}, []
    for mode in ('soft', 'commit'):
        fits[mode] = fit_calibrator([r for r in development if r['readout'] == mode],
                                   split='validation', ridge=cfg['calibration_ridge'])
        calibrated += apply_calibrator([r for r in heldout if r['readout'] == mode], fits[mode])
    state['calibrators'] = fits
    state['calibrated_test'] = write_jsonl(out / 'selected/test.calibrated.scored.jsonl', calibrated)
    state['raw'] = paired_summary({str(cfg['seed']): heldout}, n_boot=cfg['n_boot'], bootstrap_seed=0)
    state['calibrated'] = paired_summary({str(cfg['seed']): calibrated}, n_boot=cfg['n_boot'], bootstrap_seed=0)
    state['evaluation_seconds'] += time.monotonic() - start
    state.update(status='complete', wall_seconds=time.monotonic() - began)
    dump(out / 'summary.json', state)
    dump(out / 'run.json', state)
    return state


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        run(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'type': type(error).__name__,
             'error': str(error), 'wall_seconds': time.monotonic() - began})
        raise
