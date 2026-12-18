"""Calibration controls from frozen K=8 calls and native scored rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from scripts.eval.calibration.corp import corp_intervals, paired_mcb_interval, native_rows


def empirical_answer_confidence(row):
    """Confidence of the modal valid answer; failures remain in the K denominator."""
    if row['pred'] is None:
        return 0., 0
    counts = dict(zip(map(str, row['answer_support']), row['answer_counts'], strict=True))
    return counts[str(row['pred'])] / row['sample_count'], int(row['correct'])


def orient_pair(row):
    """Return SPACE Soft minus text, reversing both interval endpoints when needed."""
    if row['left'] == 'Soft' or row['left'].endswith('_Soft'):
        return row['mean'], row['low'], row['high']
    return -row['mean'], -row['high'], -row['low']


def fit_confidence_temperature(rows, epsilon=1e-6):
    """Fit one scalar T on development correctness for valid native text outputs."""
    valid = [r for r in rows if r['pred'] is not None]
    if not valid:
        return {'temperature': None, 'n_dev': len(rows), 'n_valid_dev': 0}
    x = logit(np.clip([r['conf'] for r in valid], epsilon, 1 - epsilon))
    y = np.asarray([r['correct'] for r in valid], dtype=float)
    def nll(log_t):
        z = x / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    fit = minimize_scalar(nll, bounds=(np.log(.05), np.log(100.)), method='bounded',
                          options={'xatol': 1e-6})
    return {'temperature': float(np.exp(fit.x)), 'n_dev': len(rows),
            'n_valid_dev': len(valid), 'dev_nll': float(fit.fun),
            'fit_scope': 'valid native text outputs on development; failures gated to zero at test',
            'temperature_bounds': [.05, 100.]}


def apply_confidence_temperature(rows, fit, epsilon=1e-6):
    x = logit(np.clip([r['conf'] for r in rows], epsilon, 1 - epsilon))
    p = expit(x / fit['temperature'])
    return np.asarray([float(value) if row['pred'] is not None else 0.
                       for row, value in zip(rows, p, strict=True)])


def score_c1(cfg, matrix):
    out = Path(cfg['output_dir'])
    source = {(s['task'], s['backbone'], s['method']): s for s in matrix['sources']}
    records, missing, pairs = [], [], []
    for (task, family, method), spec in source.items():
        if method not in ('SFT', 'GRPO'):
            continue
        key = f'{task}_{family}_{method}'
        sample_path = Path(matrix['output_dir']) / key / 'k8.scored.jsonl'
        if not sample_path.exists():
            missing.append({'key': key, 'reason': 'K=8 scored sample absent'}); continue
        samples = read_jsonl(sample_path)
        if len(samples) != 128 or any(r['sample_count'] != 8 for r in samples):
            raise ValueError(f'{key}: expected 128 questions and eight draws each')
        ids = [str(r['id']) for r in samples]
        groups = [str(r.get('group', r['id'])) for r in samples]
        if len(set(ids)) != len(ids):
            raise ValueError(f'{key}: duplicate IDs')
        p, y = (np.asarray(v) for v in zip(*(empirical_answer_confidence(r) for r in samples)))
        empirical = corp_intervals(p, y, groups, n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])
        result = {'key': key, 'task': task, 'backbone': family, 'method': method,
                  'n': len(ids), 'K': 8, 'failures': sum(r['failure_count'] for r in samples),
                  'empirical_modal_answer': empirical,
                  'sample_source': {'path': str(sample_path), 'sha256': file_digest(sample_path)}}
        space_path = Path(matrix['output_dir']) / f'{task}_{family}_SPACE/full.scored.jsonl'
        if space_path.exists():
            space = {str(r['id']): r for r in read_jsonl(space_path) if r['readout'] == 'soft'}
            if all(k in space for k in ids):
                sy = np.asarray([int(space[k]['correct']) for k in ids])
                sp = np.asarray([space[k]['conf'] for k in ids])
                pair = paired_mcb_interval(sp, p, sy, y, groups,
                                           n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])
                pairs.append({'key': key, 'contrast': 'SPACE Soft minus empirical text MCB', **pair})
                result['space_source'] = {'path': str(space_path), 'sha256': file_digest(space_path)}
        split = 'test_big' if task == 'superclevr' else 'test'
        native = native_rows(spec['summary'], examples=spec.get('examples'), split=split)
        if native:
            summary = json.loads(Path(spec['summary']).read_text())
            entries = [e for e in summary['evaluations'] if spec.get('examples') is None or
                       e['checkpoint']['examples'] == spec['examples']]
            if len(entries) != 1:
                raise ValueError(f'{key}: ambiguous native checkpoint')
            dev_descriptor = entries[0]['development_scored']
            dev_path = Path(dev_descriptor['path'])
            if file_digest(dev_path) != dev_descriptor['sha256']:
                raise ValueError(f'{key}: changed development rows')
            dev = [r for r in read_jsonl(dev_path) if r['readout'] == 'text']
            raw = {str(r['id']): r for r in native['raw'] if r['readout'] == 'text'}
            if all(k in raw for k in ids):
                aligned = [raw[k] for k in ids]
                if any(str(r.get('group', r['id'])) != g for r, g in zip(aligned, groups, strict=True)):
                    raise ValueError(f'{key}: native and sample group mismatch')
                fit = fit_confidence_temperature(dev)
                if fit['temperature'] is not None:
                    yp = np.asarray([int(r['correct']) for r in aligned])
                    raw_p = np.asarray([r['conf'] if r['pred'] is not None else 0. for r in aligned])
                    cal_p = apply_confidence_temperature(aligned, fit)
                    result['native_confidence_temperature'] = {
                        'fit': fit,
                        'raw_failure_gated': corp_intervals(raw_p, yp, groups,
                            n_boot=cfg['bootstrap_replicates'], seed=cfg['seed']),
                        'temperature_scaled': corp_intervals(cal_p, yp, groups,
                            n_boot=cfg['bootstrap_replicates'], seed=cfg['seed']),
                        'development_source': dev_descriptor, 'test_source': native['provenance']['raw'],
                        'same_answers_as_empirical_modal': int(sum(
                            str(r['pred']) == str(s['pred']) for r, s in zip(aligned, samples, strict=True)))}
            else:
                result['native_confidence_temperature'] = {'status': 'native test IDs do not cover K=8 sample'}
        records.append(result)
    output = {'config': cfg, 'records': records, 'paired_mcb': pairs, 'missing': missing}
    (out / 'c1.json').write_text(json.dumps(output, indent=2) + '\n')
    with (out / 'c1.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['key', 'n', 'K', 'empirical_brier', 'empirical_mcb', 'empirical_mcb_low',
                         'empirical_mcb_high', 'dev_temperature', 'native_scaled_brier',
                         'native_scaled_mcb', 'native_scaled_mcb_low', 'native_scaled_mcb_high'])
        for r in records:
            empirical = r['empirical_modal_answer']; native = r.get('native_confidence_temperature', {})
            mapped = native.get('temperature_scaled', {})
            writer.writerow([r['key'], r['n'], r['K'], empirical['brier']['mean'],
                empirical['mcb']['mean'], empirical['mcb']['low'], empirical['mcb']['high'],
                native.get('fit', {}).get('temperature'), mapped.get('brier', {}).get('mean'),
                mapped.get('mcb', {}).get('mean'), mapped.get('mcb', {}).get('low'),
                mapped.get('mcb', {}).get('high')])
    return output


def score_c3(cfg):
    matrix = json.loads(Path(cfg['matrix_results']).read_text())
    extension = json.loads(Path(cfg['extension_results']).read_text())
    rows = []
    for n, pairs in ((128, matrix['paired']), (512, extension['paired_space_minus_text'])):
        for pair in pairs:
            left, right = pair['left'], pair['right']
            if n == 128:
                if {left, right} not in ({'Soft', 'SFT'}, {'Soft', 'GRPO'}):
                    continue
                task, family = pair['task'], pair['backbone']
                method = right if left == 'Soft' else left
            else:
                if not left.endswith('_Soft') or not right.endswith(('_SFT', '_GRPO')):
                    continue
                task, family, method = right.rsplit('_', 2)
            mean, low, high = orient_pair(pair)
            rows.append({'task': task, 'backbone': family, 'comparison': f'Soft minus {method}',
                         'n_questions': n, 'K': 8, 'mean': mean, 'low': low, 'high': high,
                         'ordering': 'Soft lower' if high < 0 else 'Soft higher' if low > 0 else 'unresolved',
                         'source': cfg['matrix_results'] if n == 128 else cfg['extension_results']})
    out = Path(cfg['output_dir'])
    (out / 'c3.json').write_text(json.dumps({'config': cfg, 'rows': rows,
        'source_sha256': {p: file_digest(p) for p in
            (cfg['matrix_results'], cfg['extension_results'])}}, indent=2) + '\n')
    with (out / 'c3.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    c3 = score_c3(cfg)
    c1 = score_c1(cfg, matrix)
    print(json.dumps({'c3_comparisons': len(c3), 'c1_cells': len(c1['records']),
                      'c1_missing': c1['missing']}))


if __name__ == '__main__':
    main()
