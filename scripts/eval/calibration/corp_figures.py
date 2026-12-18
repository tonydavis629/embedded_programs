"""Render CORP reliability and sampled classwise diagnostics from frozen rows."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from scripts.eval.calibration.corp import native_rows, prepared


def _pav(p, y, grid):
    return IsotonicRegression(y_min=0., y_max=1., out_of_bounds='clip').fit(p, y).predict(grid)


def _band(p, grid, replicates, seed):
    """Pointwise CORP consistency band under the calibrated Bernoulli null."""
    rng = np.random.default_rng(seed)
    simulations = np.stack([_pav(p, rng.binomial(1, p), grid) for _ in range(replicates)])
    return np.quantile(simulations, [.025, .975], axis=0)


def reliability_diagrams(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    grouped, provenance = {}, {}
    for source in matrix['sources']:
        task, backbone, method = source['task'], source['backbone'], source['method']
        native = native_rows(source['summary'], examples=source.get('examples'),
                             split='test_big' if task == 'superclevr' else 'test')
        if native is None:
            continue
        for arm in (('Soft', 'Commit') if method == 'SPACE' else (method,)):
            grouped.setdefault((task, backbone), {})[arm] = prepared(native['raw'], None, task, arm)
            provenance.setdefault((task, backbone), {})[arm] = native['provenance']['raw']
    for job in matrix['jobs'] + matrix.get('cached_jobs', []):
        if job['method'] != 'ZeroShot':
            continue
        task, backbone = job['task'], job['backbone']
        native = native_rows(job['source_summary'], split='test_big' if task == 'superclevr' else 'test')
        if native:
            grouped.setdefault((task, backbone), {})['ZeroShot'] = prepared(native['raw'], None, task, 'ZeroShot')
            provenance.setdefault((task, backbone), {})['ZeroShot'] = native['provenance']['raw']
    descriptions = []
    for (task, backbone), arms in sorted(grouped.items()):
        ordered = [arm for arm in ('Soft', 'Commit', 'SFT', 'GRPO', 'ZeroShot') if arm in arms]
        fig, axes = plt.subplots(1, len(ordered), figsize=(3.4 * len(ordered), 3.8), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        grid = np.linspace(0, 1, 101)
        for i, (arm, ax) in enumerate(zip(ordered, axes, strict=True)):
            d = arms[arm]; p, y = d['p'], d['y']
            curve = _pav(p, y, grid)
            lower, upper = _band(p, grid, cfg['consistency_band_replicates'], cfg['seed'] + i)
            ax.fill_between(grid, lower, upper, alpha=.2, color='gray', label='95% null band')
            ax.plot(grid, grid, '--', lw=1, color='black', label='perfect calibration')
            ax.step(grid, curve, where='post', lw=1.6, label='PAV/CORP')
            ax.hist(p, bins=25, range=(0, 1), weights=np.full(len(p), .07 / len(p)),
                    color='steelblue', alpha=.35, label='forecast density')
            ax.set_title(f'{arm}  n={len(y):,}')
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel('Raw top-label confidence')
            if i == 0:
                ax.set_ylabel('Correctness frequency')
        axes[-1].legend(loc='lower right', fontsize=7)
        fig.suptitle(f'{task.upper()} · {backbone} · raw confidence · test/OOD')
        fig.tight_layout()
        path = out / f'corp_reliability_{task}_{backbone}.png'
        fig.savefig(path, dpi=160); plt.close(fig)
        descriptions.append({'task': task, 'backbone': backbone, 'path': str(path),
                             'arms': ordered, 'provenance': provenance[task, backbone],
                             'band': 'pointwise 95% calibrated-Bernoulli null consistency band'})
    return descriptions


def _class_curve(probs, outcomes, bins=8):
    probs, outcomes = np.asarray(probs), np.asarray(outcomes)
    unique, inverse = np.unique(probs, return_inverse=True)
    target = max(12, int(np.ceil(len(probs) / bins)))
    chunks, pending = [], []
    for i in range(len(unique)):
        pending.extend(np.flatnonzero(inverse == i))
        if len(pending) >= target:
            chunks.append(pending); pending = []
    if pending:
        if chunks:
            chunks[-1].extend(pending)
        else:
            chunks.append(pending)
    return [(float(np.mean(probs[chunk])), float(np.mean(outcomes[chunk])), len(chunk))
            for chunk in chunks]


def classwise_diagrams(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    all_jobs = matrix['jobs'] + matrix.get('cached_jobs', [])
    descriptors = []
    for task in ('gsm8k', 'sat', 'clutrr', 'superclevr', 'cub'):
        selected = read_jsonl(matrix['selected_inputs'][task]['path'])
        ids = [str(row['id']) for row in selected]
        for backbone in ('qwen', 'gemma'):
            jobs = [j for j in all_jobs if (j['task'], j['backbone']) == (task, backbone)]
            if not jobs:
                continue
            answers = {str(r['id']): str(r['answer']) for r in read_jsonl(jobs[0]['answers'])}
            classes = [name for name, count in Counter(answers[k] for k in ids).most_common()
                       if count >= cfg['classwise_min_positives']][:cfg['classwise_max_classes']]
            if not classes:
                descriptors.append({'task': task, 'backbone': backbone,
                                    'reason': 'No class meets the prespecified frequency threshold on 128 questions'})
                continue
            sources, source_files = {}, {}
            exact_path = Path(matrix['output_dir']) / f'{task}_{backbone}_SPACE/full.scored.jsonl'
            if exact_path.exists():
                scored = read_jsonl(exact_path)
                for arm in ('Soft', 'Commit'):
                    sources[arm] = {str(r['id']): r for r in scored if r['readout'].lower() == arm.lower()}
                    source_files[arm] = {'path': str(exact_path), 'sha256': file_digest(exact_path)}
            for job in jobs:
                if job['method'] not in ('SFT', 'GRPO', 'ZeroShot'):
                    continue
                score_path = Path(job['output_dir']) / 'k8.scored.jsonl'
                if score_path.exists():
                    sources[job['method']] = {str(r['id']): r for r in read_jsonl(score_path)}
                    source_files[job['method']] = {'path': str(score_path), 'sha256': file_digest(score_path)}
            if 'GRPO' not in sources:
                available = sorted((j for j in matrix.get('curve_jobs', [])
                    if (j['task'], j['backbone'], j.get('method')) == (task, backbone, 'GRPO')
                    and (Path(j['output_dir']) / 'k8.scored.jsonl').exists()),
                    key=lambda j: j['checkpoint']['examples'])
                if available:
                    checkpoint = available[-1]
                    label = f"GRPO@{checkpoint['checkpoint']['examples']}"
                    sources[label] = {str(r['id']): r for r in read_jsonl(
                        Path(checkpoint['output_dir']) / 'k8.scored.jsonl')}
                    path = Path(checkpoint['output_dir']) / 'k8.scored.jsonl'
                    source_files[label] = {'path': str(path), 'sha256': file_digest(path)}
            fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3.5), sharex=True, sharey=True)
            axes = np.atleast_1d(axes)
            plotted = []
            for cls, ax in zip(classes, axes, strict=True):
                outcomes = [int(answers[k] == cls) for k in ids]
                for arm in ('Soft', 'Commit', 'SFT', 'GRPO',
                            *sorted(k for k in sources if k.startswith('GRPO@')), 'ZeroShot'):
                    indexed = sources.get(arm)
                    if not indexed or any(k not in indexed for k in ids):
                        continue
                    probs = []
                    for key in ids:
                        row = indexed[key]
                        support = row['answer_support']
                        values = row['probs'] if arm in ('Soft', 'Commit') else [c / row['sample_count']
                                                                             for c in row['answer_counts']]
                        probs.append(sum(v for label, v in zip(support, values, strict=True) if str(label) == cls))
                    curve = _class_curve(probs, outcomes)
                    ax.plot([r[0] for r in curve], [r[1] for r in curve], marker='o', ms=3, lw=1, label=arm)
                    plotted.append(arm)
                ax.plot([0, 1], [0, 1], '--', lw=.8, color='black')
                ax.set_title(f'{cls} ({sum(outcomes)} positives)')
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                ax.set_xlabel('Forecast class probability')
            axes[0].set_ylabel('Class frequency')
            axes[-1].legend(fontsize=7)
            fig.suptitle(f'{task.upper()} · {backbone} · shared 128 questions; text K=8')
            fig.tight_layout()
            path = out / f'classwise_{task}_{backbone}.png'
            fig.savefig(path, dpi=160); plt.close(fig)
            descriptors.append({'task': task, 'backbone': backbone, 'path': str(path),
                                'classes': classes, 'arms': sorted(set(plotted)), 'n_questions': 128,
                                'text_samples_per_question': 8,
                                'supplementary_curve_arm': next((a for a in sources if a.startswith('GRPO@')), None),
                                'provenance': {arm: source_files[arm] for arm in set(plotted)}})
    return descriptors


def curve_plots(out):
    source = out / 'accuracy_matched_curves.json'
    if not source.exists():
        return []
    records = json.loads(source.read_text())['points']
    descriptions = []
    for task in ('clutrr', 'superclevr'):
        for backbone in ('qwen', 'gemma'):
            rows = [r for r in records if (r['task'], r['backbone']) == (task, backbone)]
            if not rows:
                continue
            for readout, metric in (('raw', 'panel_shared_mcb'),
                                    ('failure_gated', 'panel_shared_failure_gated_mcb'),
                                    ('dev_calibrated', 'panel_shared_dev_mcb')):
                fig, ax = plt.subplots(figsize=(6, 4))
                for arm in ('Soft', 'SFT', 'GRPO'):
                    series = sorted((r for r in rows if r['arm'] == arm and r.get(metric) is not None),
                                    key=lambda r: r['examples'])
                    if series:
                        ax.plot([r['panel_shared_accuracy'] for r in series],
                                [r[metric] for r in series], marker='o', lw=1.4, label=arm)
                ax.set_xlabel('OOD accuracy on shared panel questions')
                ax.set_ylabel(f'{readout.replace("_", " ").title()} top-label MCB (PAV)')
                ax.set_title(f'{task.upper()} · {backbone} · common n={rows[0]["panel_shared_n"]:,}')
                ax.legend(); fig.tight_layout()
                suffix = {'raw': '', 'failure_gated': '_failure_gated',
                          'dev_calibrated': '_dev'}[readout]
                path = out / f'accuracy_matched_mcb{suffix}_{task}_{backbone}.png'
                fig.savefig(path, dpi=160); plt.close(fig)
                descriptions.append({'task': task, 'backbone': backbone, 'readout': readout, 'path': str(path)})
    return descriptions


def main(cfg):
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    report = {'corp_reliability': reliability_diagrams(cfg, out),
              'classwise': classwise_diagrams(cfg, out), 'accuracy_matched_mcb': curve_plots(out)}
    (out / 'figure_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: len(value) for key, value in report.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    main(json.loads(Path(args.config).read_text()))
