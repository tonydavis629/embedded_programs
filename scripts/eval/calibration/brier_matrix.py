"""Score frozen complete or sampled answer laws for the paper's five datasets."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from embedded_programs.evaluation.paper_study.answer_marginal import (
    answer_law, distribution_brier, entry_for, sample_brier, sample_counts)
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, verified, write_jsonl
from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from scripts.eval.calibration.brier_sampling import dump

TASKS = ('gsm8k', 'sat', 'clutrr', 'superclevr', 'cub')
ARMS = ('SFT', 'GRPO', 'Soft', 'Commit')


def interval(values, groups, cfg):
    """Resample public question groups, preserving scene/image clustering."""
    return cluster_bootstrap_ci(values, [0.] * len(values), groups,
                                n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])


def metrics(rows, *, sampled, cfg):
    score = sample_brier if sampled else distribution_brier
    values = [score(r) for r in rows]
    groups = [r.get('group', r['id']) for r in rows]
    failures = [r['failure_count'] / r['sample_count'] if sampled else r['failure_p'] for r in rows]
    return {'n': len(rows), 'brier': interval(values, groups, cfg),
            'failure_probability': sum(failures) / len(rows),
            'question_scores': [{'id': r['id'], 'group': g, 'brier': v, 'failure': f}
                                for r, g, v, f in zip(rows, groups, values, failures, strict=True)]}


def complete_source(source, cfg):
    """Read public distributions; the isolated scorer alone sees references."""
    task, family = source['task'], source['backbone']
    summary_path = Path(source['summary'])
    summary = json.loads(summary_path.read_text())
    remote = RemoteArtifacts(summary_path) if (summary_path.parent.parent / 'verification.json').exists() else None
    resolve = remote.resolve if remote else Path
    split = 'test_big' if task == 'superclevr' else 'test'
    provenance = {'source': source, 'summary_sha256': file_digest(summary_path)}
    if task == 'cub':
        exports = json.loads(Path(cfg['space_exports']['cub']).read_text())
        export = next(r for r in exports['sources'] if r['backbone'] == family)
        forecasts = verified(export['predictions'])
        training = json.loads(Path(summary['training_summary']['path']).read_text())
        manifest = json.loads(Path(training['config']['manifest']).read_text())
        support = list(range(len(forecasts[0]['probs'])))
        provenance['distribution_export'] = export
    elif task == 'gsm8k':
        exports = json.loads(Path(cfg['space_exports']['gsm8k']).read_text())
        export = next(r for r in exports['sources']
                      if (r['source']['task'], r['source']['backbone']) == (task, family))
        forecasts = verified(export['predictions'])
        manifest = json.loads(resolve(summary['training_config']['manifest']).read_text())
        support = None
        provenance['distribution_export'] = {k: export[k] for k in
            ('predictions', 'checkpoint', 'weights_sha256', 'replay', 'reproduces_archived_predictions')}
    else:
        entry = entry_for(summary, source.get('examples'))
        descriptor = entry['splits'][split]['predictions']
        path = resolve(descriptor['path'])
        if file_digest(path) != descriptor['sha256']:
            raise ValueError('archived forecast changed')
        forecasts = read_jsonl(path)
        manifest = json.loads(resolve(summary['training_config']['manifest']).read_text())
        provenance.update(checkpoint=entry['checkpoint'], predictions=descriptor)
        if task == 'clutrr':
            from embedded_programs.clutrr.algebra import KinshipAlgebra
            support = list(KinshipAlgebra().relations)
            forecasts = [r for r in forecasts if r['length'] >= 5]
        elif task == 'superclevr':
            from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
            support = list(ANSWER_VOCAB)
        else:
            supervision = summary['training_config']['supervision']
            if not supervision['answers'] or supervision['program'] != 'none':
                raise ValueError('SAT SPACE must be answer-only')
            support = None
    laws = [answer_law(r, task=task, support=support) for r in forecasts]
    output = Path(cfg['output_dir']) / source.get('key', f'{task}_{family}_SPACE')
    frozen = write_jsonl(output / 'full.predictions.jsonl', laws)
    scored = score_frozen(frozen['path'], resolve(manifest['splits'][split]['answers']['path']), task=task)
    provenance['scored'] = write_jsonl(output / 'full.scored.jsonl', scored)
    ids = [r['id'] for r in verified(cfg['selected_inputs'][task])]
    records = []
    for mode in ('soft', 'commit'):
        full = [r for r in scored if r['readout'] == mode]
        indexed = {r['id']: r for r in full}
        rows = [indexed[key] for key in ids]
        if len(rows) != cfg['n_questions']:
            raise ValueError('SPACE question subset is incomplete')
        key = f"{source['key']}_{mode.title()}" if 'key' in source else f'{task}_{family}_{mode.title()}'
        result = {'key': key, 'task': task, 'backbone': family,
                  'arm': mode.title(), 'status': 'complete', 'estimator': 'exact complete answer law',
                  'samples_per_question': None, 'provenance': provenance, **metrics(rows, sampled=False, cfg=cfg),
                  'full_pool': {'n': len(full), 'brier': sum(map(distribution_brier, full)) / len(full),
                                'failure_probability': sum(r['failure_p'] for r in full) / len(full)}}
        records.append(result)
        dump(output / f'{mode}.metrics.json', result)
    return records


def sampled_source(job, cfg):
    output = Path(job['output_dir'])
    summary_path = output / 'summary.json'
    if not summary_path.exists() and 'cached_calls' not in job:
        return None
    count = cfg['samples_per_question']
    cached_metrics = output / f'k{count}.metrics.json'
    if cached_metrics.exists():
        return json.loads(cached_metrics.read_text())
    sampling = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    calls_path = job.get('cached_calls')
    if not calls_path:
        # Read the calls inside this folder, not at the recorded path: samples made on another host
        # record that host's paths.
        calls_path = str(output / Path(sampling['calls']['path']).name)
        if file_digest(calls_path) != sampling['calls']['sha256']:
            raise ValueError(f'calls file does not match its sampling summary: {calls_path}')
    cached = read_jsonl(calls_path)
    inputs = verified(job['inputs'])
    if [r['id'] for r in cached] != [r['id'] for r in inputs]:
        raise ValueError('cached question order differs')
    if len(cached) != cfg['n_questions'] or any(len(r['calls']) < count for r in cached):
        return None
    # Changing K selects a predeclared prefix, without altering the original calls.
    forecasts = [{'id': row['id'], **row['metadata'],
                  **sample_counts([c['pred'] for c in saved['calls'][:count]])}
                 for row, saved in zip(inputs, cached, strict=True)]
    frozen = write_jsonl(output / f'k{count}.predictions.jsonl', forecasts)
    rows = score_frozen(frozen['path'], job['answers'], task=job['task'])
    scored = write_jsonl(output / f'k{count}.scored.jsonl', rows)
    result = {'key': job['key'], 'task': job['task'], 'backbone': job['backbone'],
              'arm': job['method'], 'status': 'complete', 'estimator': 'unbiased fair multicategory Brier',
              'budget_scope': job.get('budget_scope', 'iso-data'),
              'samples_per_question': cfg['samples_per_question'], 'provenance': {
                  'sampling_summary': str(summary_path) if sampling else None,
                  'calls': {'path': calls_path, 'sha256': file_digest(calls_path)}, 'scored': scored,
                  'checkpoint': job['checkpoint'], 'weights_sha256': job['weights_sha256']},
              **metrics(rows, sampled=True, cfg=cfg)}
    dump(cached_metrics, result)
    return result


def comparison(records, cfg):
    paired = []
    for task in TASKS:
        for family in ('qwen', 'gemma'):
            cohort = [r for r in records if r['status'] == 'complete' and
                      (r['task'], r['backbone']) == (task, family)]
            for left, right in combinations(cohort, 2):
                a = {r['id']: r for r in left['question_scores']}
                b = {r['id']: r for r in right['question_scores']}
                if a.keys() != b.keys():
                    raise ValueError('paired arms have different question sets')
                ids = sorted(a)
                if any(a[k]['group'] != b[k]['group'] for k in ids):
                    raise ValueError('paired arms have different question groups')
                differences = [a[k]['brier'] - b[k]['brier'] for k in ids]
                # Numerically identical laws must not acquire a spurious strict CI.
                differences = [0. if abs(d) < 1e-12 else d for d in differences]
                paired.append({'task': task, 'backbone': family, 'left': left['arm'], 'right': right['arm'],
                    **interval(differences, [a[k]['group'] for k in ids], cfg)})
    return paired


def report(result, cfg):
    complete = [r for r in result['rows'] if r['status'] == 'complete']
    lines = ['# Multiclass Brier: five datasets, two backbones, trained and zero-shot arms', '',
        f"Completed {len(complete)}/{len(result['rows'])} requested cells. Each primary cell uses the same "
        f"{cfg['n_questions']} publicly selected questions within its dataset. Text methods use "
        f"{cfg['samples_per_question']} independent samples per question at temperature 1, top-p 1 and "
        'top-k 0, with native stopping rules. SPACE uses its complete saved distribution. '
        'CLUTRR uses OOD chain lengths ≥5; Super-CLEVR uses test_big; the others use test. '
        'Failed outputs remain a wrong category. Lower is better.', '',
        '| Dataset | Backbone | Arm | Brier [95% CI] | Failure probability / sample rate | Status |',
        '|---|---|---|---:|---:|---|']
    for row in result['rows']:
        b = row.get('brier')
        score = f"{b['mean']:.4f} [{b['low']:.4f}, {b['high']:.4f}]" if b else '—'
        fail = f"{row['failure_probability']:.2%}" if b else '—'
        lines.append(f"| {row['task']} | {row['backbone']} | {row['arm']} | {score} | {fail} | {row['status']} |")
    lines += ['', '## Metric and scope', '',
        'The standard multiclass Brier score is sum_c (p_c - 1[c=y])², summing over answer classes '
        'and one failure class (score range 0–2). An all-failure forecast scores 2. '
        'For K samples, the unbiased fair multicategory estimator is '
        '1 - 2*n_y/K + sum_c n_c*(n_c-1)/(K*(K-1)); repeated samples count. '
        'Equivalent numeric answers are combined before squaring. References are accessed only '
        'by the isolated frozen-output scorer. No smoothing, calibrator fitting, or model selection.', '',
        'Intervals use 10,000 paired bootstrap replicates of public question groups (scenes for '
        'Super-CLEVR, images for CUB). These are descriptive, unadjusted pilot intervals conditional '
        'on one trained checkpoint; they do not separately estimate Monte Carlo uncertainty for '
        'each question. Paired differences below 1e-12 are treated as numerical ties. '
        'Brier assesses overall probabilistic answer quality, including '
        'calibration and discrimination; it is not interchangeable with ECE or binary correctness Brier.', '',
        'SPACE CLUTRR conditions on legal derivations; CUB uses its score softmax, including after '
        'argument commitment; SAT Soft conditions on retained formula hypotheses. SAT Commit is '
        'the deterministic hard verdict, so its answer forecast is a point mass; its recorded formula '
        'confidence is not used as answer confidence. SAT checkpoints are answer-only. GSM8K uses '
        'exact numeric classes, while the existing accuracy metric retains its tolerance.', '',
        'GSM8K SPACE uses the previously exported full-law replay, which changed some archived '
        'predictions. These scores describe that disclosed replay, not an exact reconstruction of '
        'the original accuracy table. SPACE full-pool scores below are supplementary; comparisons '
        'with sampled baselines use only the matched 128-question subset.', '',
        'Zero-shot follows the policy of the existing Table 1 row. Gemma Super-CLEVR uses '
        'thinking on with its original separate thinking and call caps; other zero-shot rows '
        'use thinking off. Earlier samples are retained; a reduced K uses the fixed first K '
        'calls on each question, independent of their outcomes.', '',
        '## Complete SPACE laws on the full evaluation pool', '',
        '| Dataset | Backbone | Readout | n | Brier | Failure probability |', '|---|---|---|---:|---:|---:|']
    for row in complete:
        if 'full_pool' in row:
            f = row['full_pool']
            lines.append(f"| {row['task']} | {row['backbone']} | {row['arm']} | {f['n']} | {f['brier']:.4f} | {f['failure_probability']:.2%} |")
    lines += ['', '## Paired differences', '',
        '| Dataset | Backbone | Difference | Mean [95% CI] |', '|---|---|---|---:|']
    for row in result['paired']:
        lines.append(f"| {row['task']} | {row['backbone']} | {row['left']} − {row['right']} | "
                     f"{row['mean']:.4f} [{row['low']:.4f}, {row['high']:.4f}] |")
    lines += ['', '## Missing and pending cells', '']
    for row in result['rows']:
        if row['status'] != 'complete':
            lines.append(f"- {row['key']}: {row.get('reason', row['status'])}")
    lines += ['', '## Supplementary checkpoints at a different training budget', '',
        'These rows are excluded from the primary iso-data ranking and table replacement.', '',
        '| Dataset | Backbone | Arm | Training budget | Brier [95% CI] | Failure rate |',
        '|---|---|---|---|---:|---:|']
    for row in result['supplementary']:
        b = row['brier']
        lines.append(f"| {row['task']} | {row['backbone']} | {row['arm']} | {row['budget_scope']} | "
                     f"{b['mean']:.4f} [{b['low']:.4f}, {b['high']:.4f}] | {row['failure_probability']:.2%} |")
    lines += ['', '## Config and reproduction', '',
        f"Full configuration: [{Path(cfg['config_path']).name}]({cfg['config_path']}).",
        f"Config SHA256: {file_digest(cfg['config_path'])}.",
        f"CPU aggregation: python scripts/eval/calibration/brier_matrix.py --config {cfg['config_path']}",
        'Sampling workers use paper_brier_sampling.py with the same config and --device cuda:0 / cuda:1.',
        'Per-cell provenance, checkpoints, selected input hashes, samples, and paired scores are in '
        f"[results.json]({Path(cfg['output_dir']) / 'results.json'}).", '']
    Path(cfg['report']).write_text('\n'.join(lines))


def run(cfg):
    output = Path(cfg['output_dir'])
    records = []
    curve_records = []
    for source in cfg['sources'] + cfg.get('curve_sources', []):
        if source['method'] != 'SPACE':
            continue
        folder = output / source.get('key', f"{source['task']}_{source['backbone']}_SPACE")
        destination = curve_records if 'key' in source else records
        if all((folder / f'{mode}.metrics.json').exists() for mode in ('soft', 'commit')):
            destination.extend(json.loads((folder / f'{mode}.metrics.json').read_text()) for mode in ('soft', 'commit'))
        else:
            destination.extend(complete_source(source, cfg))
    for job in cfg['jobs'] + cfg.get('cached_jobs', []):
        record = sampled_source(job, cfg)
        if record:
            records.append(record)
    available = {r['key']: r for r in records}
    missing = {r['key']: r for r in cfg['unavailable']}
    failed = {}
    for job in cfg['jobs']:
        failure = Path(job['output_dir']) / 'failure.json'
        if failure.exists():
            failed[job['key']] = json.loads(failure.read_text())['error']
    rows = []
    for task in TASKS:
        for family in ('qwen', 'gemma'):
            for arm in ARMS + (('ZeroShot',) if cfg.get('include_zero_shot') else ()):
                key = f'{task}_{family}_{arm}'
                status = ('unavailable' if key in missing else 'failed' if key in failed
                          else 'incomplete' if time.time() >= cfg['deadline_unix'] else 'pending')
                reason = missing.get(key, {}).get('reason', failed.get(key,
                    'Deadline reached; incomplete sample budgets are not scored' if status == 'incomplete'
                    else 'fixed-budget sampling queued or running'))
                rows.append(available.get(key, {'key': key, 'task': task, 'backbone': family, 'arm': arm,
                    'status': status, 'reason': reason}))
    supplementary = [r for job in cfg.get('supplementary_jobs', [])
                     if (r := sampled_source(job, cfg)) is not None]
    curve_records.extend(r for job in cfg.get('curve_jobs', [])
                         if job.get('kind') != 'native_checkpoint'
                         and (r := sampled_source(job, cfg)) is not None)
    result = {'config': cfg, 'updated_unix': time.time(), 'rows': rows,
              'supplementary': supplementary, 'curve_rows': curve_records, 'paired': comparison(rows, cfg)}
    dump(output / 'results.json', result)
    with (output / 'results.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['dataset', 'backbone', 'arm', 'status', 'n', 'samples_per_question', 'brier',
                         'ci_low', 'ci_high', 'failure_probability'])
        for row in rows:
            b = row.get('brier', {})
            writer.writerow([row['task'], row['backbone'], row['arm'], row['status'], row.get('n'),
                             row.get('samples_per_question'), b.get('mean'), b.get('low'), b.get('high'),
                             row.get('failure_probability')])
    report(result, cfg)
    print(json.dumps({'completed': len(available), 'report': cfg['report']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text()) | {'config_path': str(Path(args.config).resolve())}
    run(config)
