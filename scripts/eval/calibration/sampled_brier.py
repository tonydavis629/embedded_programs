"""Fixed-budget multiclass Brier evaluation, extending previously frozen draws."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.data import digest, file_digest, verified, write_jsonl
from embedded_programs.evaluation.paper_study.sequence_probability import sample_to_count
from scripts.eval.calibration.clutrr_probability import brier_comparison


def extend_source(source, cfg, inputs, output):
    """Reuse verified calls and sample only the missing fixed-budget prefix."""
    output.mkdir(parents=True, exist_ok=True)
    old_rows = verified(source['calls'])
    if [r['id'] for r in old_rows] != [r['id'] for r in inputs]:
        raise ValueError('cached samples belong to different questions')
    calls = [r['calls'] for r in old_rows]
    if any(len(c) > cfg['brier_samples'] for c in calls):
        raise ValueError('cached sample count exceeds the fixed budget')
    weights = Path(source['checkpoint']['path']) / 'trainable.pt'
    if file_digest(weights) != source['weights_sha256']:
        raise ValueError('checkpoint changed')
    method = source['source']['method']
    began = time.monotonic()
    print(f'Loading {method}; extending to {cfg["brier_samples"]} draws per question', flush=True)
    backend = build_backend(dict(source['training_config'], device=cfg['device']))
    backend.restore(source['checkpoint']['path'])
    backend.model.eval()
    backend.model.requires_grad_(False)
    prompts = backend.prompts(inputs)
    if digest(prompts) != source['prompt_sha256']:
        raise ValueError('public prompts changed')
    # The extension uses a fresh stream, never restarting the original seed.
    torch.manual_seed(cfg['extension_seed'])
    reused = sum(map(len, calls))
    sample_to_count(backend, inputs, prompts, calls, count=cfg['brier_samples'],
        batch=cfg['generation_batch'], output=output / 'calls.partial.jsonl', method=method)
    record = {key: source[key] for key in ('source', 'checkpoint', 'weights_sha256',
                                          'training_config', 'prompt_sha256')}
    record.update({'reused_calls': source['calls'], 'reused_draw_count': reused,
        'new_draw_count': sum(map(len, calls)) - reused, 'seconds': time.monotonic() - began,
        'extension_seed': cfg['extension_seed'], 'generation_config': backend.model.generation_config.to_dict(),
        'environment': {'torch': torch.__version__, 'device': torch.cuda.get_device_name()},
        'calls': write_jsonl(output / 'calls.jsonl',
            [{'id': r['id'], 'calls': c} for r, c in zip(inputs, calls, strict=True)])})
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    (output / 'sampling.summary.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def report(result, cfg):
    """Write estimates and paired uncertainty with the complete experiment config."""
    brier = result['brier']
    ci = lambda r: f"{r['mean']:.4f} [{r['low']:.4f}, {r['high']:.4f}]"
    n = result['n_questions']
    lines = ['# Qwen CLUTRR: 128-draw multiclass Brier evaluation', '',
        f"Same {n} fixed OOD questions; exactly {cfg['brier_samples']} independent draws per question "
        'for SFT and GRPO. SPACE Soft uses its complete saved answer distribution. '
        'Failure is an additional wrong outcome; every question remains in the primary score. '
        'Lower is better; the multiclass Brier convention sums over classes (range 0–2).', '',
        '| Model | Multiclass Brier [95% CI] | Failure probability / sample rate |', '|---|---:|---:|']
    for method, row in brier['methods'].items():
        lines.append(f"| {method} | {ci(row['brier'])} | {row['failure_rate']:.2%} |")
    lines += ['', 'Baselines use the unbiased fair multicategory Brier estimator '
        '`1 - 2*n_y/K + sum_c n_c*(n_c-1)/(K*(K-1))`, retaining repeated samples. '
        'The fixed total budget supersedes the preceding adaptive NLL sampling budget: '
        'cached draws are retained and the remainder uses a fresh random seed. '
        'Reference answers are accessed only by the isolated scorer after all predictions are frozen.', '',
        'Intervals use 10,000 paired question-bootstrap replicates over distinct public groups. '
        'They are unadjusted descriptive intervals for this pilot, not population-wide calibration claims.', '',
        '| Paired difference | Mean [95% CI] |', '|---|---:|']
    for name, row in brier['paired_differences'].items():
        lines.append(f'| {name} | {ci(row)} |')
    common = brier['conditional_common_subset']
    lines += ['', '## Conditional-on-valid diagnostic', '',
        f"The common eligible subset has {common['n']}/{n} questions with at least two valid draws "
        'for each baseline. This selected subset is secondary to the all-question score. '
        'SPACE’s saved law already conditions on legal symbolic execution.', '',
        '| Model | Conditional Brier [95% CI] |', '|---|---:|']
    for method, row in common['methods'].items():
        lines.append(f'| {method} | {ci(row)} |')
    lines += ['', '| Paired conditional difference | Mean [95% CI] |', '|---|---:|']
    for name, row in common['paired_differences'].items():
        lines.append(f'| {name} | {ci(row)} |')
    lines += ['', f"New generation took {sum(r['seconds'] for r in result['results']):.1f} seconds "
        'including model loading. Temperature 1, top-p 1, top-k 0; native stopping rules and '
        '128-token generation cap are unchanged. No training or model selection was performed.', '',
        '## Config and reproduction', '', '```bash',
        f"python scripts/eval/calibration/sampled_brier.py --config {cfg['config_path']}", '```', '',
        '```json', json.dumps(cfg, indent=2), '```', '']
    Path(cfg['report']).write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text()) | {'config_path': str(Path(args.config).resolve())}
    torch.set_num_threads(cfg['cpu_threads'])
    previous = json.loads(Path(cfg['sampled_summary']).read_text())
    inputs = verified(previous['selected_inputs'])
    if len({r['metadata']['group'] for r in inputs}) != len(inputs):
        raise ValueError('use a cluster bootstrap for repeated groups')
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    result = {'config': cfg, 'n_questions': len(inputs), 'selected_inputs': previous['selected_inputs'], 'results': []}
    for source in previous['results']:
        target = output / source['source']['method']
        saved = target / 'sampling.summary.json'
        result['results'].append(json.loads(saved.read_text()) if saved.exists()
            else extend_source(source, cfg, inputs, target))
        (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    calls = {s['source']['method']: {r['id']: r['calls'] for r in verified(s['calls'])}
             for s in result['results']}
    manifest = json.loads(Path(previous['config']['manifest']).read_text())
    result['brier'] = brier_comparison(cfg, previous, inputs, calls, output,
                                     manifest['splits']['test']['answers']['path'])
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    report(result, cfg)
    print('Completed ' + cfg['report'], flush=True)


if __name__ == '__main__':
    main()
