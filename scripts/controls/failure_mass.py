"""Score SPACE's legal/pruned mass as a failure class without renormalizing."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from embedded_programs.evaluation.paper_study.answer_marginal import distribution_brier
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from embedded_programs.clutrr.algebra import KinshipAlgebra
from scripts.eval.calibration.corp import corp_intervals, paired_mcb_interval


def unconditional_brier(row):
    """Brier of the answer law times legal mass, plus residual failure mass."""
    mass = row['legal_mass']
    if not 0. <= mass <= 1.:
        raise ValueError('legal mass outside [0,1]')
    return (1. - 2. * mass * row['observed_probability']
            + mass * mass * sum(p * p for p in row['probs']) + (1. - mass) ** 2)


def top_label_with_failure(row, task):
    """Top class of the full law, treating an abstention as an incorrect label."""
    answer = row['conf'] * row['legal_mass'] if task == 'clutrr' else row['conf']
    failure = 1. - row['legal_mass'] if task == 'clutrr' else row['failure_p']
    abstain = failure > answer
    return (failure if abstain else answer), (0 if abstain else int(row['correct'])), abstain


def interval(values, groups, cfg):
    return cluster_bootstrap_ci(values, [0.] * len(values), groups,
                                n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])


def score_rows(task, family, readout, rows, ids, cfg, source):
    by_id = {str(r['id']): r for r in rows if r['readout'] == readout}
    selected = [by_id[k] for k in ids]
    if any(str(r['id']) != k for r, k in zip(selected, ids, strict=True)):
        raise ValueError('selection not aligned')
    groups = [str(r.get('group', r['id'])) for r in selected]
    y = np.asarray([int(r['correct']) for r in selected])
    top = [top_label_with_failure(r, task) for r in selected]
    top_p = np.asarray([r[0] for r in top])
    top_y = np.asarray([r[1] for r in top])
    if task == 'clutrr':
        brier = [unconditional_brier(r) for r in selected]
        p = np.asarray([r['conf'] * r['legal_mass'] if r['pred'] is not None else 0.
                        for r in selected])
        old_brier = [1 - 2 * r['observed_probability'] + sum(v * v for v in r['probs'])
                     for r in selected]
        old_p = np.asarray([r['conf'] if r['pred'] is not None else 0. for r in selected])
        failure = [1 - r['legal_mass'] for r in selected]
        delta_brier = interval(np.asarray(brier) - np.asarray(old_brier), groups, cfg)
        delta_mcb = paired_mcb_interval(top_p, old_p, top_y, y, groups,
                                        n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])
    else:
        brier = [distribution_brier(r) for r in selected]
        p = np.asarray([r['conf'] if r['pred'] is not None else 0. for r in selected])
        failure = [r['failure_p'] for r in selected]
        delta_brier = delta_mcb = None
    result = {'task': task, 'backbone': family, 'n': len(ids), 'readout': readout.title(),
              'prediction_convention': 'full-law top label including failure; abstention is always incorrect',
              'brier': interval(brier, groups, cfg),
              'corp': corp_intervals(top_p, top_y, groups,
                                     n_boot=cfg['bootstrap_replicates'], seed=cfg['seed']),
              'fixed_answer_corp': corp_intervals(p, y, groups,
                                                  n_boot=cfg['bootstrap_replicates'], seed=cfg['seed']),
              'mean_failure_mass': float(np.mean(failure)),
              'median_failure_mass': float(np.median(failure)),
              'abstain_dominates_answer_count': int(sum(r[2] for r in top)),
              'accuracy': float(np.mean(y)), 'full_law_top_label_accuracy': float(np.mean(top_y)),
              'source': source}
    if task == 'clutrr':
        result['conditional_baseline'] = {
            'brier': interval(old_brier, groups, cfg),
            'corp': corp_intervals(old_p, y, groups,
                                   n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])}
        result['unconditional_minus_conditional'] = {'brier': delta_brier, 'mcb': delta_mcb}
    return result


def clutrr_rows(cfg, family):
    export_dir = Path(cfg['mass_exports'][family])
    summary_path = export_dir / 'summary.json'
    if not summary_path.exists():
        return None, None
    summary = json.loads(summary_path.read_text())
    desc = summary['predictions']
    if file_digest(desc['path']) != desc['sha256']:
        raise ValueError('mass export changed')
    source = json.loads(Path(summary['source_summary']).read_text())
    manifest = json.loads(Path(source['training_config']['manifest']).read_text())
    answers = manifest['splits']['test']['answers']
    if file_digest(answers['path']) != answers['sha256']:
        raise ValueError('test scoring source changed')
    scored = score_frozen(desc['path'], answers['path'], task='clutrr',
                          answer_support=list(KinshipAlgebra().relations))
    scored_path = export_dir / 'scored.jsonl'
    if scored_path.exists():
        if read_jsonl(scored_path) != scored:
            raise ValueError('existing frozen scoring differs from replay')
    else:
        write_jsonl(scored_path, scored)
    archived_path = Path(cfg['space_laws']['clutrr'][family])
    archived = {(str(r['id']), r['readout']): r for r in read_jsonl(archived_path)}
    drift = {}
    for mode in ('soft', 'commit'):
        current = [r for r in scored if r['readout'] == mode]
        prior = [archived[(str(r['id']), mode)] for r in current]
        drift[mode] = {'changed_answers': sum(a['pred'] != b['pred'] for a, b in zip(current, prior, strict=True)),
                       'max_absolute_confidence_change': max(abs(a['conf'] - b['conf'])
                                                               for a, b in zip(current, prior, strict=True)),
                       'n': len(current)}
    return scored, {'predictions': desc, 'scored': {'path': str(scored_path),
                                                    'sha256': file_digest(scored_path)},
                    'source_summary': summary['source_summary'], 'answers_sha256': answers['sha256'],
                    'archived_law': {'path': str(archived_path), 'sha256': file_digest(archived_path)},
                    'replay_drift_vs_archived': drift}


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    records, missing = [], []
    selections = {}
    for task in ('clutrr', 'superclevr'):
        selections[task] = {}
        for n in (128, 512):
            desc = cfg['selection'][task][str(n)]
            if file_digest(desc['path']) != desc['sha256']:
                raise ValueError('question selection changed')
            selections[task][n] = [str(r['id']) for r in read_jsonl(desc['path'])]
            if len(selections[task][n]) != n:
                raise ValueError('question selection size differs')
        if not set(selections[task][128]) <= set(selections[task][512]):
            raise ValueError('128 set is not a subset of 512')
    for family in ('qwen', 'gemma'):
        rows, source = clutrr_rows(cfg, family)
        if rows is None:
            missing.append({'task': 'clutrr', 'backbone': family, 'reason': 'GPU mass export queued'});
        else:
            for mode in ('soft', 'commit'):
                for n in (128, 512):
                    records.append(score_rows('clutrr', family, mode, rows,
                                              selections['clutrr'][n], cfg, source))
        path = Path(cfg['space_laws']['superclevr'][family])
        rows = read_jsonl(path)
        if any(abs(sum(r['probs']) + r['failure_p'] - 1.) > 1e-5 for r in rows if r['readout'] == 'soft'):
            raise ValueError('Super-CLEVR law is not normalized with failure mass')
        source = {'path': str(path), 'sha256': file_digest(path),
                  'status': 'already unnormalized; residual mass retained as failure in frozen law'}
        for mode in ('soft', 'commit'):
            for n in (128, 512):
                records.append(score_rows('superclevr', family, mode, rows,
                                          selections['superclevr'][n], cfg, source))
    report = {'config': str(config_path), 'config_sha256': file_digest(config_path),
              'records': records, 'missing': missing,
              'note': 'CUB has no legal/pruned-mass normalizer; no C2 CUB row is defined.'}
    (out / 'c2.json').write_text(json.dumps(report, indent=2) + '\n')
    with (out / 'c2.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['task', 'backbone', 'readout', 'n', 'brier', 'brier_low', 'brier_high',
                         'mcb', 'mcb_low', 'mcb_high', 'mean_failure_mass',
                         'delta_brier', 'delta_brier_low', 'delta_brier_high'])
        for r in records:
            b,m = r['brier'],r['corp']['mcb'];d=r.get('unconditional_minus_conditional',{}).get('brier',{})
            writer.writerow([r['task'],r['backbone'],r['readout'],r['n'],b['mean'],b['low'],b['high'],
                             m['mean'],m['low'],m['high'],r['mean_failure_mass'],
                             d.get('mean'),d.get('low'),d.get('high')])
    print(json.dumps({'scored': len(records), 'missing': missing}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    run(parser.parse_args().config)
