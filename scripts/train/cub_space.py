"""Live CUB SPACE: answer-only species NLL through reader LoRA and compiled bird table.

Uses the frozen experiment's head, scale, optimizer, OneCycle schedule, image pools
and effective batch size. Microbatches only bound activation memory. Test predictions
are frozen before scoring, and test scores never select a checkpoint.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from embedded_programs.cub.readout import CubReadout
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, training_labels, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump, summarize, synchronize
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.live_reader import image_inputs, live_image_tokens, prepare_reader_backbone
from embedded_programs.cub.objectives import exact_loss
from embedded_programs.cub.reader import AttributeReadHead, image_token_id, image_tokens_from_inputs, load_vlm
from embedded_programs.superclevr.reader.vlm import limit_pixels


def features(model, processor, rows, cfg):
    inputs = image_inputs(processor, rows, device=cfg['device'])
    return live_image_tokens(model, inputs, n_img=cfg['n_img'], img_token_id=image_token_id(processor))


def save_checkpoint(out, model, head, scale, cfg, epoch, presentations):
    path = out / 'checkpoints' / f'epoch_{epoch:03d}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'head': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                'lora': {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                'scale': scale.detach().cpu(), 'args': cfg,
                'epoch': epoch, 'presentations': presentations}, path)
    return {'path': str(path), 'sha256': file_digest(path), 'epoch': epoch,
            'presentations': presentations}


def restore(checkpoint, model, head, scale):
    saved = torch.load(checkpoint['path'], map_location='cpu', weights_only=True)
    head.load_state_dict(saved['head'])
    set_peft_model_state_dict(model, saved['lora'])
    with torch.no_grad():
        scale.copy_(saved['scale'])


@torch.no_grad()
def predict(model, processor, head, tool, scale, rows, cfg):
    """This boundary accepts public rows only; answer sidecars are not accessible here."""
    model.eval()
    reader = CubReadout(head, tool, scale, temperature=cfg['temperature']).eval()
    predictions = []
    for start in range(0, len(rows), cfg['eval_batch']):
        chunk = rows[start:start + cfg['eval_batch']]
        h, m = features(model, processor, chunk, cfg)
        output = reader(h, m)
        for mode in ('soft', 'commit'):
            for row, pred, conf in zip(chunk, output[mode]['pred'].tolist(),
                                       output[mode]['conf'].tolist(), strict=True):
                predictions.append({'id': row['id'], **row['metadata'], 'readout': mode,
                    'pred': pred, 'conf': conf, 'truncated': False,
                    'confidence_kind': 'softmax_of_scaled_class_score'})
    return predictions


def evaluate(model, processor, head, tool, scale, rows, cfg, manifest, split, directory):
    predictions = predict(model, processor, head, tool, scale, rows, cfg)
    entry = write_jsonl(directory / f'{split}.predictions.jsonl', predictions)
    scored = score_frozen(entry['path'], manifest['splits'][split]['answers']['path'], task='cub')
    return {'predictions': entry, 'scored': write_jsonl(directory / f'{split}.scored.jsonl', scored),
            'metrics': summarize(scored)}


def train_step(model, processor, head, tool, scale, optimizer, rows, labels, cfg):
    model.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.
    for start in range(0, len(rows), cfg['micro_batch']):
        chunk = rows[start:start + cfg['micro_batch']]
        h, m = features(model, processor, chunk, cfg)
        posterior = head.posterior(h.float(), m.float(), cfg['temperature'])
        result = exact_loss(posterior, tool, labels[start:start + len(chunk)], scale=scale, commit=False)
        (result['loss'] * (len(chunk) / len(rows))).backward()
        loss_sum += float(result['loss'].detach()) * len(chunk)
    lora = [p for p in model.parameters() if p.requires_grad]
    lora_norm = torch.nn.utils.clip_grad_norm_(lora, 1., error_if_nonfinite=True)
    head_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {'loss': loss_sum / len(rows), 'lora_gradient_norm': float(lora_norm),
            'head_gradient_norm': float(head_norm)}


def build(cfg):
    """Initialize the head/scale exactly as the frozen run before loading the LoRA model."""
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    summary = json.loads(Path(cfg['feature_summary']).read_text())
    manifest = json.loads(Path(cfg['manifest']).read_text())
    assert summary['manifest_sha256'] == file_digest(cfg['manifest'])
    cache = torch.load(summary['features']['train']['path'], mmap=True, map_location='cpu', weights_only=True)
    tool = BirdIdentifier(load_bird_db(Path(cfg['database_root'])), rule=cfg['rule']).to(cfg['device'])
    head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values,
        value_mask=tool.value_mask, hidden=cache['hidden'].shape[-1], dim=cfg['dim'],
        n_layers=cfg['layers']).to(cfg['device'])
    with torch.no_grad():
        scores = tool(head.posterior(cache['hidden'][:cfg['batch_size']].to(cfg['device']).float(),
            cache['mask'][:cfg['batch_size']].to(cfg['device']).float(), cfg['temperature']))
        scale = torch.nn.Parameter(1. / scores.std().clamp(min=1e-6))
    # Isolate initialization randomness so the image shuffle matches the frozen recipe.
    with torch.random.fork_rng(devices=[torch.device(cfg['device'])]):
        model, processor = load_vlm(cfg['vlm'], device=cfg['device'])
        if cfg['backbone'] == 'qwen':
            limit_pixels(processor, cfg['max_image_pixels'])
    return model, processor, head, tool, scale, manifest, cache


def attach(model, cfg):
    with torch.random.fork_rng(devices=[torch.device(cfg['device'])]):
        return prepare_reader_backbone(model, read_layer=cfg['read_layer'], rank=cfg['lora_rank'],
            alpha=cfg['lora_alpha'], linear_attention=cfg['backbone'] == 'qwen',
            checkpointing=cfg['gradient_checkpointing'])


def optimizer_for(model, head, scale, cfg):
    lora = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW([{'params': list(head.parameters()) + lora},
                              {'params': [scale], 'lr': .01}], lr=cfg['lr'], weight_decay=.01)


def preflight(cfg):
    """Real-image parity, answer-loss overfit, residual/LoRA checks and timed updates."""
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    model, proc, head, tool, scale, manifest, cache = build(cfg)
    rows = load_inputs(manifest, 'train')
    # Exact original extraction batch membership/padding is necessary for bitwise parity.
    count = json.loads(Path(cfg['feature_summary']).read_text())['config']['batch_size']
    inputs = image_inputs(proc, rows[:count], device=cfg['device'])
    with torch.no_grad():
        frozen, mask = image_tokens_from_inputs(model, inputs, read_layer=cfg['read_layer'],
            n_img=cfg['n_img'], img_token_id=image_token_id(proc))
        frozen = frozen.half()
    report = {'config': cfg, 'historical_cache_equal': torch.equal(frozen.cpu(), cache['hidden'][:count]),
        'historical_cache_max_error': float((frozen.cpu().float() - cache['hidden'][:count].float()).abs().max()),
        'historical_mask_equal': torch.equal(mask.cpu().bool(), cache['mask'][:count])}
    model = attach(model, cfg).eval()
    with torch.no_grad():
        zero, zm = live_image_tokens(model, inputs, n_img=cfg['n_img'], img_token_id=image_token_id(proc))
    report.update(zero_lora_equal=torch.equal(zero, frozen), zero_mask_equal=torch.equal(zm, mask.bool()),
        zero_lora_max_error=float((zero.float() - frozen.float()).abs().max()),
        lora_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    dump(out / 'preflight.json', report)
    assert report['zero_lora_equal'] and report['zero_mask_equal'], report
    assert report['historical_cache_equal'] and report['historical_mask_equal'], report
    del inputs, frozen, zero, cache
    train_answers = training_labels(manifest, programs=False)
    labels = torch.tensor([train_answers[r['id']]['answer'] for r in rows], device=cfg['device'])
    # Different species, training split only. No test/dev answers are opened by this probe.
    other = next(i for i in range(1, len(rows)) if labels[i] != labels[0])
    small_rows, small_y = [rows[0], rows[other]], labels[[0, other]]
    opt = optimizer_for(model, head, scale, cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        initial, _ = features(model, proc, small_rows, cfg)
    curve = []
    for step in range(cfg['overfit_steps']):
        item = train_step(model, proc, head, tool, scale, opt, small_rows, small_y, cfg)
        curve.append(item)
        if step % 5 == 0:
            print(json.dumps({'preflight_overfit_step': step, **item}), flush=True)
    model.eval()
    with torch.no_grad():
        final, m = features(model, proc, small_rows, cfg)
        logits = tool(head.posterior(final.float(), m.float())) * scale
    report.update(overfit_curve=curve, overfit_accuracy=float((logits.argmax(-1) == small_y).float().mean()),
        lora_changed=any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before),
        residual_max_change=float((final.float() - initial.float()).abs().max()))
    assert report['lora_changed'] and report['residual_max_change'] > 0
    assert max(x['lora_gradient_norm'] for x in curve) > 0
    assert report['overfit_accuracy'] == 1. and curve[-1]['loss'] < curve[0]['loss'] * .25
    seconds = []
    for step in range(cfg['benchmark_steps'] + 2):
        offset = step * cfg['batch_size']
        synchronize(cfg['device'])
        start = time.monotonic()
        train_step(model, proc, head, tool, scale, opt,
                   rows[offset:offset + cfg['batch_size']], labels[offset:offset + cfg['batch_size']], cfg)
        synchronize(cfg['device'])
        if step >= 2:
            seconds.append(time.monotonic() - start)
    rate = cfg['batch_size'] * len(seconds) / sum(seconds)
    report.update(status='passed', benchmark_step_seconds=seconds, images_per_second=rate,
        full_budget_training_hours=cfg['expected_presentations'] / rate / 3600,
        peak_gpu_gb=torch.cuda.max_memory_allocated(cfg['device']) / 1e9)
    dump(out / 'preflight.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('overfit_curve', 'config')}), flush=True)


def run(cfg):
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'run.json').exists(), 'preserve existing training records'
    began = time.monotonic()
    model, proc, head, tool, scale, manifest, cache = build(cfg)
    del cache
    model = attach(model, cfg)
    pools = {s: load_inputs(manifest, s) for s in ('train', 'validation', 'test')}
    assert len(pools['train']) == cfg['expected_train_images']
    answers = training_labels(manifest, programs=False)
    labels = torch.tensor([answers[r['id']]['answer'] for r in pools['train']], device=cfg['device'])
    optimizer = optimizer_for(model, head, scale, cfg)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[cfg['lr'], .01],
        total_steps=cfg['epochs'] * math.ceil(len(labels) / cfg['batch_size']), pct_start=.1)
    state = {'config': cfg, 'status': 'training', 'launched_at': datetime.now(timezone.utc).isoformat(),
        'manifest_sha256': file_digest(cfg['manifest']), 'presentations': 0, 'updates': 0,
        'history': [], 'checkpoints': [], 'fixed_evaluations': {}, 'training_seconds': 0.,
        'source_sha256': {p: file_digest(p) for p in [__file__, 'embedded_programs/cub/live_reader.py',
            'embedded_programs/cub/reader.py', 'embedded_programs/core/lm_family.py']},
        'selection': 'maximum validation Soft accuracy; no test checkpoint selection'}
    initial = save_checkpoint(out, model, head, scale, cfg, 0, 0)
    state['initial_checkpoint'] = initial
    dump(out / 'run.json', state)
    best = -1.
    for epoch in range(1, cfg['epochs'] + 1):
        order = torch.randperm(len(labels)).tolist()
        started, losses, lora_grads = time.monotonic(), [], []
        for offset in range(0, len(order), cfg['batch_size']):
            idx = order[offset:offset + cfg['batch_size']]
            item = train_step(model, proc, head, tool, scale, optimizer,
                             [pools['train'][i] for i in idx], labels[idx], cfg)
            scheduler.step()
            state['presentations'] += len(idx)
            state['updates'] += 1
            losses.append(item['loss'] * len(idx))
            lora_grads.append(item['lora_gradient_norm'])
            if state['updates'] % 20 == 0:
                print(json.dumps({'epoch': epoch, 'presentations': state['presentations'], **item}), flush=True)
        synchronize(cfg['device'])
        elapsed = time.monotonic() - started
        state['training_seconds'] += elapsed
        checkpoint = save_checkpoint(out, model, head, scale, cfg, epoch, state['presentations'])
        state['checkpoints'].append(checkpoint)
        validation = evaluate(model, proc, head, tool, scale, pools['validation'], cfg, manifest,
                              'validation', out / f'epoch_{epoch:03d}')
        row = {'epoch': epoch, 'presentations': state['presentations'], 'loss': sum(losses) / len(labels),
               'lora_gradient_norm': sum(lora_grads) / len(lora_grads), 'seconds': elapsed,
               'images_per_second': len(labels) / elapsed, 'validation': validation,
               'ordered_image_ids_sha256': digest([pools['train'][i]['id'] for i in order])}
        state['history'].append(row)
        accuracy = validation['metrics']['soft']['acc']
        if accuracy > best:
            best = accuracy
            state['best_checkpoint'], state['best_validation'] = checkpoint, validation
        state['wall_seconds'] = time.monotonic() - began
        dump(out / 'run.json', state)
        print(json.dumps(row), flush=True)
        # Reserve the final hour for prescribed checkpoint tests and artifact generation.
        if time.monotonic() - began > cfg['max_training_hours'] * 3600:
            break
    fixed = set(cfg['fixed_epochs']) | {state['checkpoints'][-1]['epoch']}
    chosen = {c['epoch']: c for c in state['checkpoints'] if c['epoch'] in fixed}
    chosen[state['best_checkpoint']['epoch']] = state['best_checkpoint']
    state['status'] = 'evaluating'
    dump(out / 'run.json', state)
    for epoch, checkpoint in chosen.items():
        restore(checkpoint, model, head, scale)
        result = evaluate(model, proc, head, tool, scale, pools['test'], cfg, manifest,
                          'test', out / f'epoch_{epoch:03d}')
        state['fixed_evaluations'][str(epoch)] = result
        dump(out / 'run.json', state)
        print(json.dumps({'test_epoch': epoch, 'metrics': result['metrics']}), flush=True)
    state['test'] = state['fixed_evaluations'][str(state['best_checkpoint']['epoch'])]
    state.update(status='complete', wall_seconds=time.monotonic() - began,
                 below_budget=state['presentations'] < cfg['expected_presentations'])
    dump(out / 'run.json', state)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    try:
        (preflight if args.preflight else run)(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'error': str(error),
                                                      'type': type(error).__name__})
        raise
