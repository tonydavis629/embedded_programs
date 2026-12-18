"""CLUTRR multiclass Brier scores and shared-call-pool answer NLL bounds."""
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

from embedded_programs.evaluation.paper_study.answer_marginal import (
    conditional_bounds, discovered_law, distribution_brier, interval, nll_bounds, sample_brier,
    sample_counts, shared_calls)
from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, verified, write_jsonl
from embedded_programs.evaluation.paper_study.sequence_probability import score_call_tree
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.stats import paired_bootstrap_ci
from embedded_programs.clutrr.algebra import KinshipAlgebra
from embedded_programs.core.lm_family import precise_linear_prefill


def bootstrap(values, cfg):
    return paired_bootstrap_ci(values, n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])


def brier_comparison(cfg, previous, inputs, calls, output, reference):
    ids = [r['id'] for r in inputs]
    space = [r for r in read_jsonl(Path(previous['config']['output_dir']) / 'space.predictions.jsonl')
             if r['readout'] == 'soft']
    # Complete declared SPACE law: a failed/empty law is assigned to the failure category.
    space = [dict(r, failure_p=max(0., 1. - sum(r['probs']))) for r in space]
    frozen = write_jsonl(output / 'space.predictions.jsonl', space)
    scored = score_frozen(frozen['path'], reference, task='clutrr', answer_support=list(KinshipAlgebra().relations))
    space_index = {r['id']: r for r in scored}
    values = {'SPACE': {key: distribution_brier(space_index[key]) for key in ids}}
    records = {'SPACE': {'predictions': frozen, 'scored': write_jsonl(output / 'space.scored.jsonl', scored),
                         'brier': bootstrap(list(values['SPACE'].values()), cfg),
                         'failure_rate': sum(r['failure_p'] for r in scored) / len(scored)}}
    conditional = {}
    for method, rows in calls.items():
        predicted = []
        for key in ids:
            draws = rows[key][:cfg['brier_samples']]
            if len(draws) != cfg['brier_samples']:
                raise ValueError('fixed sample prefix is incomplete')
            predicted.append({'id': key, **sample_counts([c['pred'] for c in draws])})
        frozen = write_jsonl(output / method / 'counts.predictions.jsonl', predicted)
        scored = score_frozen(frozen['path'], reference, task='clutrr')
        values[method] = {r['id']: sample_brier(r) for r in scored}
        conditional[method] = {r['id']: sample_brier(r, conditional=True) for r in scored}
        records[method] = {'predictions': frozen,
            'scored': write_jsonl(output / method / 'counts.scored.jsonl', scored),
            'brier': bootstrap(list(values[method].values()), cfg),
            'failure_rate': sum(r['failure_count'] / r['sample_count'] for r in scored) / len(scored),
            'questions_without_two_valid_draws': sum(v is None for v in conditional[method].values())}
    common = [key for key in ids if all(conditional[m][key] is not None for m in conditional)
              and space_index[key]['failure_p'] < 1.]
    conditional['SPACE'] = values['SPACE']
    result = {'methods': records, 'paired_differences': {}, 'conditional_common_subset': {
        'n': len(common), 'ids': common, 'methods': {}, 'paired_differences': {}}}
    for method in records:
        result['conditional_common_subset']['methods'][method] = bootstrap([conditional[method][key] for key in common], cfg)
    for a, b in (('SFT', 'SPACE'), ('GRPO', 'SPACE'), ('GRPO', 'SFT')):
        result['paired_differences'][a + ' - ' + b] = bootstrap([values[a][key] - values[b][key] for key in ids], cfg)
        result['conditional_common_subset']['paired_differences'][a + ' - ' + b] = bootstrap(
            [conditional[a][key] - conditional[b][key] for key in common], cfg)
    return result


def rescore(source, cfg, inputs, candidates, old_calls, output, reference):
    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    training = dict(source['training_config'], device=cfg['device'])
    weights = Path(source['checkpoint']['path']) / 'trainable.pt'
    if file_digest(weights) != source['weights_sha256']:
        raise ValueError('checkpoint changed')
    torch.manual_seed(cfg['seed'])
    backend = build_backend(training)
    backend.restore(source['checkpoint']['path'])
    backend.model.eval()
    backend.model.requires_grad_(False)
    # Match the earlier sampler's FP32 Torch linear-attention prefill, with a
    # single deterministic scoring convention for both sets of adapter weights.
    precise_linear_prefill(backend.model)
    prompts = backend.prompts(inputs)
    if digest(prompts) != source['prompt_sha256']:
        raise ValueError('public evaluation prompt changed')
    actual = backend.execute_many([row for row, pool in zip(inputs, candidates) for _ in pool],
                                  [c['tokens'] for pool in candidates for c in pool])
    if actual != [c['pred'] for pool in candidates for c in pool]:
        raise ValueError('shared calls no longer execute to their frozen answers')
    scored_calls, diagnostics = score_call_tree(backend.model, prompts, candidates,
        pad_id=backend.tokenizer.pad_token_id, device=cfg['device'], batch=cfg['score_batch'],
        progress=lambda message: print(source['source']['method'] + ': ' + message, flush=True))
    model_metadata = {'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
                      'precision': 'BF16 weights, FP32 Torch linear-attention chunk rule and vocabulary normalization'}
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    record = {'checkpoint': source['checkpoint'], 'weights_sha256': source['weights_sha256'],
              'training_config': training, 'prompt_sha256': digest(prompts), 'diagnostics': diagnostics,
              'environment': model_metadata, 'pools': {}}
    record['calls'] = write_jsonl(output / 'rescored_calls.jsonl',
        [{'id': row['id'], 'calls': pool} for row, pool in zip(inputs, scored_calls, strict=True)])
    # Freeze both sets before scoring; identical per-sequence probabilities let us
    # distinguish pool expansion from the numerical change versus cached generation.
    forecasts = {}
    for name in ('own', 'shared'):
        laws = []
        for row, pool in zip(inputs, scored_calls, strict=True):
            own = {tuple(c['tokens']) for c in old_calls[row['id']]}
            chosen = pool if name == 'shared' else [c for c in pool if tuple(c['tokens']) in own]
            laws.append({'id': row['id'], **discovered_law(chosen)})
        forecasts[name] = write_jsonl(output / (name + '.predictions.jsonl'), laws)
    for name, frozen in forecasts.items():
        scored = score_frozen(frozen['path'], reference, task='clutrr')
        record['pools'][name] = {'predictions': frozen,
            'scored': write_jsonl(output / (name + '.scored.jsonl'), scored),
            'nll': nll_bounds(scored), 'conditional_nll': conditional_bounds(scored),
            'clipped_nll': {str(clip): nll_bounds(scored, clip=clip) for clip in cfg['clips']}}
    record['seconds'] = time.monotonic() - began
    (output / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def report(result, cfg):
    brier = result['brier']
    ci = lambda r: f"{r['mean']:.3f} [{r['low']:.3f}, {r['high']:.3f}]"
    lines = ['# CLUTRR Qwen: SPACE, SFT and GRPO answer distributions', '',
        'On this 128-question pilot, the declared-law Brier point estimates favor SPACE, then GRPO, '
        'then SFT. The matched valid-answer comparison does not establish an ordering between SPACE '
        'and GRPO. Shared-call scoring improves answer coverage but still leaves NLL uncertainty.', '',
        'Same fixed 128 OOD questions as the preceding pilot. Lower scores are better. '
        'Brier uses the sum over classes (range 0–2), including failure as an additional outcome.', '',
        '## Fixed-sample multiclass Brier score', '',
        '| Method | Brier, mean [95% bootstrap CI] | Failure probability / sampled failure rate |',
        '|---|---:|---:|']
    for method, row in brier['methods'].items():
        lines.append(f"| {method} | {ci(row['brier'])} | {row['failure_rate']:.2%} |")
    lines += ['', 'SPACE is scored from its complete saved Soft law. SFT and GRPO use exactly the first '
        f"{cfg['brier_samples']} saved independent draws per question, chosen before any adaptive sampling extension. "
        'Repeated draws count as draws. For counts n_c, correct-answer count n_y and K draws, the estimator is '
        '`1 - 2*n_y/K + sum_c n_c*(n_c-1)/(K*(K-1))`. This is the standard unbiased multicategory '
        '[fair Brier score](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf). '
        'It estimates the underlying model’s Brier score rather than treating the empirical histogram '
        'as an exact law. Reference answers stay in the isolated frozen-output scorer.', '',
        'Paired differences resample the same question IDs together. The 128 questions have 128 distinct '
        'public groups. These are approximate question-bootstrap intervals for a small pilot, including '
        'sampling noise, not a claim of ranking every checkpoint or the full OOD population. '
        'The pairwise intervals are unadjusted descriptive comparisons.', '',
        '| Paired difference | Mean [95% CI] |', '|---|---:|']
    for name, stats in brier['paired_differences'].items():
        lines.append(f'| {name} | {ci(stats)} |')
    common = brier['conditional_common_subset']
    lines += ['', '## Conditioning on a valid answer', '',
        'SPACE’s CLUTRR law conditions on legal symbolic execution. In the primary Brier table the '
        'text-to-tool laws retain failed-call mass; this compares the declared complete procedures. '
        'For a matched conditional comparison, failed draws are removed before estimating each text '
        'model’s conditional law. That requires at least two valid draws on a question.', '',
        f"The common public subset has **{common['n']}/128 questions** with enough valid draws for both "
        'baselines. All three methods below use those same IDs. This selected subset is a secondary '
        'diagnostic; it does not stand in for a conditional result on all 128 questions.', '',
        '| Method | Conditional Brier on common subset [95% CI] |', '|---|---:|']
    for method, stats in common['methods'].items():
        lines.append(f'| {method} | {ci(stats)} |')
    lines += ['', '| Paired conditional difference | Mean [95% CI] |', '|---|---:|']
    for name, stats in common['paired_differences'].items():
        lines.append(f'| {name} | {ci(stats)} |')
    lines += ['', '## Shared-call-pool NLL', '',
        f"A label-free union contains {result['shared_sequence_count']} distinct terminal calls across the "
        '128 questions. Every call is teacher-forced under both checkpoints, and its frozen execution '
        'result is verified. All branches from a shared token prefix use one full-vocabulary softmax '
        'from a deterministic representative forward, making the tree probability calculation internally '
        'consistent despite floating-point variation. This scores the model without restricting the '
        'vocabulary or renormalizing the candidate pool.', '',
        'Both the original own-call subset and the union below use those same rescored probabilities. '
        'Differences from the earlier cached-generation scores also include a numerical evaluation change; '
        'only the own-to-shared comparison isolates candidate-pool expansion.', '',
        '| Method / pool | Mean unexplored mass | NLL interval | Conditional-on-valid NLL interval | Correct answer absent from pool |',
        '|---|---:|---:|---:|---:|',
        f"| SPACE Soft / complete | 0 | {result['space_nll']:.3f} | {result['space_nll']:.3f} | 0 |"]
    for method, row in result['rescoring'].items():
        for name, pool in row['pools'].items():
            lines.append(f"| {method} / {name} | {pool['nll']['mean_unexplored_probability']:.2%} | "
                         f"{interval(pool['nll'])} | {interval(pool['conditional_nll'])} | "
                         f"{pool['nll']['zero_discovered_correct']} |")
    lines += ['', f"Teacher-forced rescoring took {sum(r['seconds'] for r in result['rescoring'].values()):.1f} "
        'seconds including model loading. No new calls were sampled. The Brier comparison uses the '
        'original generation draws; the new sequence scores affect only the NLL bounds.']
    lines += ['', 'These intervals allocate all unexplored mass either to or away from the observed answer. '
        'An infinite upper endpoint means the pool does not yet include a correct call on every question. '
        'It is not proof that the actual answer probability is zero. Conditioning uses the same failure '
        'definition for the two baselines and retains every question in the NLL evaluation.', '',
        'Clipped NLL at the three declared floors and numerical diagnostics are in the JSON summary. '
        'NLL and Brier are proper scores of probabilistic quality, not pure measures of calibration. '
        'A result on one does not force the same ordering on the other.', '',
        '## Config and reproduction', '', '```bash',
        f"python scripts/eval/calibration/clutrr_probability.py --config {cfg['config_path']}",
        '```', '', '```json', json.dumps(cfg, indent=2), '```', '']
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
    calls = {r['source']['method']: {row['id']: row['calls'] for row in verified(r['calls'])}
             for r in previous['results']}
    manifest = json.loads(Path(previous['config']['manifest']).read_text())
    reference = manifest['splits']['test']['answers']['path']
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    candidates = [shared_calls([calls[method][r['id']] for method in calls]) for r in inputs]
    pool = write_jsonl(output / 'shared_calls.jsonl', [{'id': r['id'], 'calls': c}
                                                     for r, c in zip(inputs, candidates, strict=True)])
    result = {'config': cfg, 'selected_inputs': previous['selected_inputs'], 'shared_calls': pool,
              'shared_sequence_count': sum(map(len, candidates)), 'rescoring': {},
              'space_nll': previous['space']['soft']['exact']['lower']}
    result['brier'] = brier_comparison(cfg, previous, inputs, calls, output, reference)
    print('Brier results: ' + json.dumps(result['brier']), flush=True)
    (output / 'brier.json').write_text(json.dumps(result['brier'], indent=2) + '\n')
    for source in previous['results']:
        method = source['source']['method']
        saved = output / method / 'summary.json'
        result['rescoring'][method] = (json.loads(saved.read_text()) if saved.exists() else
            rescore(source, cfg, inputs, candidates, calls[method], output / method, reference))
        (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    report(result, cfg)
    print('Completed ' + cfg['report'], flush=True)


if __name__ == '__main__':
    main()
