"""Matched-seed comparison of SPACE Soft with the SFT and GRPO text baselines (appendix control).

Reads frozen scored rows only (no new inference): seed 0 from the published evaluations, seeds 1
and 2 from the baseline seed plan, and the three SPACE seeds from the SPACE seed aggregation.
Reports per-seed accuracy (ID and OOD/Test), mean +/- sample SD, and the difference of 3-seed
means (SPACE Soft minus baseline) with a seed-and-question bootstrap: each replicate resamples
seeds with replacement within each method and public question groups (scene/image/story) shared
by both methods. Brier uses the paper's 128-question sampled protocol where its outputs exist.

    uv run python scripts/controls/baseline_seeds.py configs/<dataset>/<stamp>_baseline_seed_results.json
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts


def scored(summary_path, split, examples):
    """Raw scored rows of one evaluation on one split ('development' = the calibration pool)."""
    summary_path = Path(summary_path)
    record = json.loads(summary_path.read_text())
    bundle = RemoteArtifacts(summary_path) if (summary_path.parent.parent / 'verification.json').exists() else None
    if 'evaluations' in record:
        entry = next(e for e in record['evaluations'] if e['checkpoint']['examples'] == examples)
        descriptor = entry['development_scored'] if split == 'development' else entry['splits'][split]['raw_scored']
    else:  # CUB frozen-feature SPACE evaluations keep one checkpoint at the top level.
        descriptor = record['validation' if split == 'development' else 'test']['scored']
    if bundle:
        return read_jsonl(bundle.resolve(descriptor['path']))
    # Never follow the recorded absolute path: a copy restored from another host
    # records that host's paths, in its own or a symlink-resolved form, and may name a local folder of another run.
    # Read the file at its place inside this summary's own folder and check it against the summary's sha256.
    recorded, name = Path(descriptor['path']), Path(record['config']['output_dir']).name
    if name not in recorded.parts:
        raise ValueError(f'scored file is outside its evaluation folder {name}: {recorded}')
    path = summary_path.parent.joinpath(*recorded.parts[recorded.parts.index(name) + 1:])
    if file_digest(path) != descriptor['sha256']:
        raise ValueError(f'scored file does not match its summary: {path}')
    return read_jsonl(path)


def subsets(task, summary, examples, readout, rows=None):
    """Table 1 subsets: name -> rows of one readout. `rows` names scored files directly
    (the CUB reader-LoRA SPACE runs keep per-epoch files instead of an evaluation summary)."""
    keep = lambda rows: [r for r in rows if r['readout'] == readout]
    if rows:
        return {name: keep(read_jsonl(path)) for name, path in rows.items()}
    if task == 'clutrr':
        test = keep(scored(summary, 'test', examples))
        return {'ID': [r for r in test if r['length'] < 5], 'OOD': [r for r in test if r['length'] >= 5]}
    if task == 'superclevr':
        return {'ID': keep(scored(summary, 'test_small', examples)), 'OOD': keep(scored(summary, 'test_big', examples))}
    return {'ID': keep(scored(summary, 'development', examples)), 'OOD': keep(scored(summary, 'test', examples))}


def matrix(seed_rows, ids):
    """seeds x questions correctness, in the shared id order."""
    out = np.zeros((len(seed_rows), len(ids)))
    for s, rows in enumerate(seed_rows):
        by_id = {r['id']: r['correct'] for r in rows}
        if by_id.keys() != set(ids):
            raise ValueError('seeds were scored on different questions')
        out[s] = [by_id[i] for i in ids]
    return out


def bootstrap(space, base, groups, n_boot, seed):
    """Seed-and-question bootstrap of mean(SPACE seeds) - mean(baseline seeds)."""
    rng = np.random.default_rng(seed)
    labels, cluster = np.unique(groups, return_inverse=True)
    # Per-cluster correct counts for each seed, so a cluster replicate is a weighted sum.
    a = np.stack([np.bincount(cluster, weights=row, minlength=len(labels)) for row in space])
    b = np.stack([np.bincount(cluster, weights=row, minlength=len(labels)) for row in base])
    size = np.bincount(cluster, minlength=len(labels))
    w = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=n_boot).astype(float)
    n = w @ size
    acc_a, acc_b = (a @ w.T) / n, (b @ w.T) / n  # seeds x replicates
    sa = rng.integers(0, len(space), (n_boot, len(space)))
    sb = rng.integers(0, len(base), (n_boot, len(base)))
    cols = np.arange(n_boot)[:, None]
    diffs = acc_a[sa, cols].mean(1) - acc_b[sb, cols].mean(1)
    point = space.mean() - base.mean()
    lo, hi = np.quantile(diffs, [.025, .975])
    return {'difference': point, 'ci95': [lo, hi], 'p_le_0': float((diffs <= 0).mean())}


def seed_brier(entry):
    """Brier of one seed on the paper's 128 shared questions, when computed."""
    path = entry.get('brier_metrics')
    return json.loads(Path(path).read_text())['brier']['mean'] if path and Path(path).exists() else None


def space_brier(cfg):
    """Exact-distribution Brier of SPACE seeds on the same 128 questions, with the paper's scorer.

    The published CUB SPACE reader (reader-LoRA, 20260925_170500_cub_adopt) has full class laws
    only for seed 0, so CUB SPACE seeds 1 and 2 have no Brier here.
    """
    from scripts.eval.calibration.brier_matrix import complete_source
    brier = json.loads(Path(cfg['brier_config']).read_text())
    for cell in cfg['cells']:
        for seed in cell['space_seeds'][1:]:
            if cell['task'] == 'cub' or Path(seed['brier_metrics']).exists():
                continue
            complete_source({'task': cell['task'], 'backbone': cell['backbone'], 'summary': seed['summary'],
                             'examples': cell['presentations'],
                             'key': Path(seed['brier_metrics']).parent.name}, brier)


def baseline_brier(cfg):
    """Score every finished seed 1/2 text-baseline sampling job with the paper's scorer
    (writes k8.metrics.json next to the frozen samples; unfinished jobs are skipped)."""
    from scripts.eval.calibration.brier_matrix import sampled_source
    brier = json.loads(Path(cfg['brier_config']).read_text())
    for job in brier['jobs']:
        sampled_source(job, brier)


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {'values': values, 'mean': statistics.mean(values),
            'sd': statistics.stdev(values) if len(values) > 1 else None, 'n': len(values)}


def run(cfg):
    out = {'cells': [], 'config': cfg}
    space_brier(cfg)
    baseline_brier(cfg)
    for cell in cfg['cells']:
        task, n = cell['task'], cell['presentations']
        space = [subsets(task, s.get('summary'), n, 'soft', s.get('rows')) for s in cell['space_seeds']]
        result = {k: cell[k] for k in ('task', 'backbone')}
        result['space'] = {sub: describe([np.mean([r['correct'] for r in s[sub]]) for s in space]) for sub in space[0]}
        result['space']['brier'] = describe([seed_brier(s) for s in cell['space_seeds']])
        for method, seeds in cell['baselines'].items():
            ready = [s for s in seeds if Path(s['summary']).exists()]
            base = [subsets(task, s['summary'], n, 'text') for s in ready]
            arm = {'seeds': [s['seed'] for s in ready]}
            for sub in space[0]:
                arm[sub] = describe([np.mean([r['correct'] for r in b[sub]]) for b in base])
                ids = sorted(r['id'] for r in space[0][sub])
                groups = [{r['id']: r.get('group', r['id']) for r in space[0][sub]}[i] for i in ids]
                A = matrix([s[sub] for s in space], ids)
                B = matrix([b[sub] for b in base], ids)
                arm[f'{sub}_space_minus_baseline'] = bootstrap(A, B, groups, cfg['bootstrap_replicates'], cfg['seed'])
                # Seed-only view: SPACE gap relative to the baseline between-seed SD.
                sd = arm[sub]['sd']
                arm[f'{sub}_gap_over_baseline_sd'] = (A.mean() - B.mean()) / sd if sd else None
            arm['brier'] = describe([seed_brier(s) for s in ready])
            result[method] = arm
        out['cells'].append(result)
    Path(cfg['output']).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg['output']).write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    result = run(json.loads(parser.parse_args().config.read_text()))
    for cell in result['cells']:
        for method in ('SFT', 'GRPO'):
            if method in cell:
                arm = cell[method]
                print(cell['task'], cell['backbone'], method, arm['seeds'],
                      {s: (round(arm[s]['mean'], 4), arm[s]['sd'] and round(arm[s]['sd'], 4)) for s in ('ID', 'OOD')},
                      'SPACE', {s: round(cell['space'][s]['mean'], 4) for s in ('ID', 'OOD')},
                      'diff OOD', round(arm['OOD_space_minus_baseline']['difference'], 4),
                      [round(x, 4) for x in arm['OOD_space_minus_baseline']['ci95']])
