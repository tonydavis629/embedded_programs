"""Analysis-only CORP audit of frozen native evaluation forecasts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.isotonic import IsotonicRegression

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts


def corp(p, y):
    """CORP identity for scalar correctness forecasts, using PAV on this pool."""
    p = np.clip(np.asarray(p, dtype=float), 0., 1.)
    y = np.asarray(y, dtype=float)
    if not len(p):
        raise ValueError('empty score pool')
    q = IsotonicRegression(y_min=0., y_max=1., out_of_bounds='clip').fit_transform(p, y)
    brier = float(np.mean((p - y) ** 2))
    calibrated_brier = float(np.mean((q - y) ** 2))
    unc = float(np.mean((np.mean(y) - y) ** 2))
    return {'brier': brier, 'mcb': max(0., brier - calibrated_brier),
            'dsc': max(0., unc - calibrated_brier), 'unc': unc,
            'accuracy': float(np.mean(y)), 'pav_brier': calibrated_brier}


def _cluster_draws(groups, n_boot, seed):
    unique, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    rng = np.random.default_rng(seed)
    if len(unique) == len(groups):
        for _ in range(n_boot):
            yield rng.integers(len(groups), size=len(groups))
        return
    positions = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    for _ in range(n_boot):
        yield np.concatenate([positions[k] for k in rng.integers(len(unique), size=len(unique))])


def corp_intervals(p, y, groups, *, n_boot=1000, seed=0):
    """Cluster-resample and refit PAV at every replicate."""
    point = corp(p, y)
    samples = {k: [] for k in ('brier', 'mcb', 'dsc', 'unc', 'accuracy')}
    p, y = np.asarray(p), np.asarray(y)
    for ids in _cluster_draws(groups, n_boot, seed):
        fit = corp(p[ids], y[ids])
        for key in samples:
            samples[key].append(fit[key])
    return {key: {'mean': point[key], 'low': float(np.quantile(values, .025)),
                  'high': float(np.quantile(values, .975))} for key, values in samples.items()}


def recalibration_intervals(raw_p, cal_p, y, groups, *, n_boot=1000, seed=0):
    """Pair raw and dev-mapped CORP draws, including an interval on each gap."""
    raw_p, cal_p, y = np.asarray(raw_p), np.asarray(cal_p), np.asarray(y)
    keys = ('brier', 'mcb', 'dsc', 'unc', 'accuracy')
    point = (corp(raw_p, y), corp(cal_p, y))
    samples = ({key: [] for key in keys}, {key: [] for key in keys})
    gaps = {key: [] for key in ('brier', 'mcb')}
    for ids in _cluster_draws(groups, n_boot, seed):
        draws = (corp(raw_p[ids], y[ids]), corp(cal_p[ids], y[ids]))
        for side in (0, 1):
            for key in keys:
                samples[side][key].append(draws[side][key])
        for key in gaps:
            gaps[key].append(draws[0][key] - draws[1][key])
    intervals = tuple({key: {'mean': point[side][key],
                             'low': float(np.quantile(samples[side][key], .025)),
                             'high': float(np.quantile(samples[side][key], .975))}
                       for key in keys} for side in (0, 1))
    gap_intervals = {key: {'mean': point[0][key] - point[1][key],
                           'low': float(np.quantile(values, .025)),
                           'high': float(np.quantile(values, .975))} for key, values in gaps.items()}
    return (*intervals, gap_intervals)


def paired_mcb_interval(left_p, right_p, left_y, right_y, groups, *, n_boot=1000, seed=0):
    """Paired SPACE-minus-comparator MCB with public groups drawn together."""
    arrays = [np.asarray(v) for v in (left_p, right_p, left_y, right_y)]
    point = corp(arrays[0], arrays[2])['mcb'] - corp(arrays[1], arrays[3])['mcb']
    draws = [corp(arrays[0][idx], arrays[2][idx])['mcb'] -
             corp(arrays[1][idx], arrays[3][idx])['mcb']
             for idx in _cluster_draws(groups, n_boot, seed)]
    return {'mean': float(point), 'low': float(np.quantile(draws, .025)),
            'high': float(np.quantile(draws, .975)), 'n': len(arrays[0]),
            'n_groups': len(set(groups))}


def adaptive_ece(p, y, *, n_bins=10):
    """Equal-mass top-label ECE, with stable sorting for tied confidences."""
    p, y = np.asarray(p), np.asarray(y)
    order = np.argsort(p, kind='stable')
    return float(sum(len(chunk) / len(p) * abs(np.mean(p[chunk]) - np.mean(y[chunk]))
                     for chunk in np.array_split(order, min(n_bins, len(p))) if len(chunk)))


def raw_ece(p, y, *, n_bins=10):
    p, y = np.asarray(p), np.asarray(y)
    bin_ids = np.minimum((np.clip(p, 0, 1) * n_bins).astype(int), n_bins - 1)
    return float(sum(np.mean(bin_ids == k) * abs(np.mean(p[bin_ids == k]) -
                      np.mean(y[bin_ids == k])) for k in range(n_bins)
                     if np.any(bin_ids == k)))


def select_matching_checkpoint(accuracy, candidates):
    """Nearest accuracy on the same panel; ties choose the earlier checkpoint."""
    return min(candidates, key=lambda row: (abs(row['accuracy'] - accuracy),
                                            row['examples'], row['id']))


def common_accuracy(left, right):
    """Compare accuracy on the same frozen IDs when curve pools differ in size."""
    a = {key: value for key, value in zip(left['ids'], left['y'], strict=True)}
    b = {key: value for key, value in zip(right['ids'], right['y'], strict=True)}
    common = a.keys() & b.keys()
    if not common:
        raise ValueError('Curve points have no common question IDs')
    return {'n': len(common), 'left_accuracy': float(np.mean([a[k] for k in common])),
            'right_accuracy': float(np.mean([b[k] for k in common]))}


def _read_descriptor(descriptor, resolve=Path):
    path = resolve(descriptor['path'])
    if not path.exists() and '/runs/paper_comparison/' in str(path):
        path = Path('runs/paper_comparison') / str(path).split('/runs/paper_comparison/', 1)[1]
    if file_digest(path) != descriptor['sha256']:
        raise ValueError(f'Changed scored rows: {path}')
    return read_jsonl(path), {'path': str(path), 'sha256': descriptor['sha256']}


def native_rows(summary_path, *, examples=None, step=None, split='test'):
    """Select one frozen checkpoint and return both native readouts."""
    path = Path(summary_path)
    if not path.exists():
        return None
    summary = json.loads(path.read_text())
    remote = RemoteArtifacts(path) if (path.parent.parent / 'verification.json').exists() else None
    resolve = remote.resolve if remote else Path
    if 'evaluations' in summary:
        matches = [e for e in summary['evaluations']
                   if (step is None or e['checkpoint']['step'] == step) and
                      (examples is None or e['checkpoint']['examples'] == examples)]
        if len(matches) != 1:
            raise ValueError(f'{path}: expected one checkpoint, found {len(matches)}')
        data = matches[0]['splits'][split]
        raw_desc, cal_desc = data['raw_scored'], data.get('calibrated_scored')
    else:
        if 'test' not in summary:
            return None
        if split != 'test':
            raise ValueError(f'{path}: custom summary has no {split}')
        raw_desc, cal_desc = summary['test']['scored'], summary.get('calibrated_test')
    raw, raw_prov = _read_descriptor(raw_desc, resolve)
    cal, cal_prov = _read_descriptor(cal_desc, resolve) if cal_desc else (None, None)
    return {'raw': raw, 'calibrated': cal, 'provenance': {'summary': str(path),
            'summary_sha256': file_digest(path), 'raw': raw_prov, 'calibrated': cal_prov}}


def _filter(rows, task, arm):
    if task == 'clutrr':
        rows = [r for r in rows if r.get('length', 5) >= 5]
    if arm in ('Soft', 'Commit'):
        rows = [r for r in rows if r.get('readout', '').lower() == arm.lower()]
    return rows


def prepared(raw, cal, task, arm):
    """Align calibrated rows with raw fixed answers before measuring confidence."""
    rows = _filter(raw, task, arm)
    calibrated = _filter(cal, task, arm) if cal else []
    if calibrated:
        by_id = {r['id']: r for r in calibrated}
        if len(by_id) != len(rows) or any(r['correct'] != by_id[r['id']]['correct'] or
                                          r['pred'] != by_id[r['id']]['pred'] for r in rows):
            raise ValueError('Dev map changed the frozen prediction or question pool')
        calibrated = [by_id[r['id']] for r in rows]
    return {'ids': [str(r['id']) for r in rows],
            'groups': [str(r.get('group', r['id'])) for r in rows],
            'p': np.clip(np.array([r['conf'] for r in rows], dtype=float), 0., 1.),
            'y': np.array([r['correct'] for r in rows], dtype=float),
            'invalid': np.array([r['pred'] is None for r in rows], dtype=bool),
            'cal_p': np.clip(np.array([r['conf'] for r in calibrated], dtype=float), 0., 1.)
                     if calibrated else None,
            'confidence_kinds': dict(Counter(r.get('confidence_kind', 'unspecified') for r in rows))}


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _record(key, data, provenance, n_boot, seed):
    p, y = data['p'], data['y']
    if data['cal_p'] is not None:
        raw, cal, gap = recalibration_intervals(p, data['cal_p'], y, data['groups'],
                                                n_boot=n_boot, seed=seed)
    else:
        raw, cal, gap = corp_intervals(p, y, data['groups'], n_boot=n_boot, seed=seed), None, None
    row = {'key': key, 'n': len(y), 'n_groups': len(set(data['groups'])),
           'confidence_kinds': data['confidence_kinds'], 'provenance': provenance,
           'raw': raw,
           'raw_ece_10': raw_ece(p, y), 'adaptive_ece_10': adaptive_ece(p, y)}
    gated = p.copy(); gated[data['invalid']] = 0.
    row['failure_gate'] = {'invalid_n': int(data['invalid'].sum()),
        'invalid_fraction': float(np.mean(data['invalid'])),
        'invalid_raw_confidence_mean': float(np.mean(p[data['invalid']])) if data['invalid'].any() else None,
        'scores': corp(gated, y)}
    if cal is not None:
        row['dev_calibrated'] = cal
        row['recalibration_gap'] = gap
        row['calibrated_raw_ece_10'] = raw_ece(data['cal_p'], y)
        row['calibrated_adaptive_ece_10'] = adaptive_ece(data['cal_p'], y)
    return row


def _paired(left, right, n_boot, seed, *, mapped=False, failure_gated=False):
    li, ri = {key: i for i, key in enumerate(left['ids'])}, {key: i for i, key in enumerate(right['ids'])}
    ids = sorted(li.keys() & ri.keys())
    if not ids:
        raise ValueError('Paired native evaluations have no shared public question IDs')
    a, b = np.array([li[k] for k in ids]), np.array([ri[k] for k in ids])
    groups = [left['groups'][i] for i in a]
    if groups != [right['groups'][i] for i in b]:
        raise ValueError('Paired native evaluations have different public groups')
    if mapped and failure_gated:
        raise ValueError('Select one confidence transformation')
    left_p = left['cal_p'] if mapped else left['p'].copy()
    right_p = right['cal_p'] if mapped else right['p'].copy()
    if left_p is None or right_p is None:
        raise ValueError('A paired dev-mapped comparison lacks a calibrated readout')
    if failure_gated:
        left_p[left['invalid']] = 0.
        right_p[right['invalid']] = 0.
    result = paired_mcb_interval(left_p[a], right_p[b], left['y'][a], right['y'][b],
                                 groups, n_boot=n_boot, seed=seed)
    return result | {'left_pool_n': len(li), 'right_pool_n': len(ri),
                     'scope': 'whole shared pool' if len(ids) == len(li) == len(ri) else 'intersection only'}


def collect_endpoints(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    records, data, missing = [], {}, []
    for source in matrix['sources']:
        task, backbone, method = source['task'], source['backbone'], source['method']
        split = 'test_big' if task == 'superclevr' else 'test'
        native = native_rows(source['summary'], examples=source.get('examples'), split=split)
        if native is None:
            missing.append({'key': f'{task}_{backbone}_{method}', 'reason': 'native summary absent',
                            'path': source['summary']})
            continue
        for arm in (('Soft', 'Commit') if method == 'SPACE' else (method,)):
            key = f'{task}_{backbone}_{arm}'
            info = prepared(native['raw'], native['calibrated'], task, arm)
            data[key] = info
            records.append(_record(key, info, native['provenance'], cfg['bootstrap_replicates'], cfg['seed']))
    for job in matrix['jobs'] + matrix.get('cached_jobs', []):
        if job['method'] != 'ZeroShot':
            continue
        task, backbone = job['task'], job['backbone']
        native = native_rows(job['source_summary'], split='test_big' if task == 'superclevr' else 'test')
        if native is None:
            missing.append({'key': job['key'], 'reason': 'zero-shot native summary absent',
                            'path': job['source_summary']})
            continue
        info = prepared(native['raw'], native['calibrated'], task, 'ZeroShot')
        data[job['key']] = info
        records.append(_record(job['key'], info, native['provenance'], cfg['bootstrap_replicates'], cfg['seed']))
    pairs = []
    for task in ('gsm8k', 'sat', 'clutrr', 'superclevr', 'cub'):
        for backbone in ('qwen', 'gemma'):
            left = f'{task}_{backbone}_Soft'
            for arm in ('SFT', 'GRPO', 'Commit', 'ZeroShot'):
                right = f'{task}_{backbone}_{arm}'
                if left not in data or right not in data:
                    continue
                interval = _paired(data[left], data[right], cfg['bootstrap_replicates'], cfg['seed'])
                pair = {'left': left, 'right': right, **interval}
                if arm in ('SFT', 'GRPO') and data[left]['cal_p'] is not None and data[right]['cal_p'] is not None:
                    pair['dev_calibrated_mcb'] = _paired(data[left], data[right],
                        cfg['bootstrap_replicates'], cfg['seed'], mapped=True)
                if arm in ('SFT', 'GRPO'):
                    pair['failure_gated_mcb'] = _paired(data[left], data[right],
                        cfg['bootstrap_replicates'], cfg['seed'], failure_gated=True)
                pairs.append(pair)
    _json(out / 'full_pool_corp.json', {'records': records, 'paired_mcb': pairs, 'missing': missing})
    _write_csv(out / 'full_pool_corp.csv', [{**{k: r[k] for k in ('key', 'n', 'n_groups', 'confidence_kinds')},
        **{f'raw_{k}': r['raw'][k]['mean'] for k in ('accuracy', 'brier', 'mcb', 'dsc', 'unc')},
        'raw_mcb_low': r['raw']['mcb']['low'], 'raw_mcb_high': r['raw']['mcb']['high'],
        'raw_ece_10': r['raw_ece_10'], 'adaptive_ece_10': r['adaptive_ece_10'],
        'failure_n': r['failure_gate']['invalid_n'],
        'failure_raw_conf_mean': r['failure_gate']['invalid_raw_confidence_mean'],
        'failure_gated_brier': r['failure_gate']['scores']['brier'],
        'failure_gated_mcb': r['failure_gate']['scores']['mcb'],
        'cal_brier': r.get('dev_calibrated', {}).get('brier', {}).get('mean'),
        'cal_mcb': r.get('dev_calibrated', {}).get('mcb', {}).get('mean'),
        'cal_raw_ece_10': r.get('calibrated_raw_ece_10'),
        'cal_adaptive_ece_10': r.get('calibrated_adaptive_ece_10'),
        'gap_brier': r.get('recalibration_gap', {}).get('brier', {}).get('mean'),
        'gap_brier_low': r.get('recalibration_gap', {}).get('brier', {}).get('low'),
        'gap_brier_high': r.get('recalibration_gap', {}).get('brier', {}).get('high'),
        'gap_mcb': r.get('recalibration_gap', {}).get('mcb', {}).get('mean'),
        'gap_mcb_low': r.get('recalibration_gap', {}).get('mcb', {}).get('low'),
        'gap_mcb_high': r.get('recalibration_gap', {}).get('mcb', {}).get('high')} for r in records])
    _write_csv(out / 'paired_mcb.csv', pairs)
    _write_csv(out / 'paired_mcb_dev.csv', [
        {'left': r['left'], 'right': r['right'], **r['dev_calibrated_mcb']}
        for r in pairs if 'dev_calibrated_mcb' in r])
    _write_csv(out / 'paired_mcb_failure_gated.csv', [
        {'left': r['left'], 'right': r['right'], **r['failure_gated_mcb']}
        for r in pairs if 'failure_gated_mcb' in r])
    return records, data, missing


def collect_curves(cfg, out):
    expansion = json.loads(Path(cfg['figure_config']).read_text())
    matrix = json.loads(Path(cfg['matrix_results']).read_text())
    brier = {r['key']: r for r in matrix.get('curve_rows', []) + matrix['rows']}
    points, data, missing = [], {}, []
    for point in expansion['figure_points']:
        task, backbone, arm = point['task'], point['backbone'], point['arm']
        summary = point.get('source_summary', {}).get('path')
        native = native_rows(summary, step=point['checkpoint']['step'],
                             split='test_big' if task == 'superclevr' else 'test') if summary else None
        if native is None:
            run = Path(point['checkpoint']['path']).parents[1]
            examples = point['checkpoint']['examples']
            for suffix in (f'_data{examples}_evaluation', f'_curve{examples}_evaluation'):
                alternative = run.with_name(run.name + suffix) / 'summary.json'
                if alternative.exists():
                    native = native_rows(alternative, step=point['checkpoint']['step'],
                                         split='test_big' if task == 'superclevr' else 'test')
                    if native:
                        summary = str(alternative)
                        break
        if native is None:
            checkpoint_file = Path(point['checkpoint']['path']) / 'trainable.pt'
            reason = ('checkpoint weights absent' if not checkpoint_file.exists() else
                      'checkpoint exists; native curve evaluation absent')
            missing.append({'id': point['id'], 'reason': reason,
                            'checkpoint': str(checkpoint_file), 'summary': summary})
            continue
        info = prepared(native['raw'], native['calibrated'], task, arm)
        data[point['id']] = info
        cor = corp(info['p'], info['y'])
        metric = brier.get(point['metric_key'])
        row = {'id': point['id'], 'panel': point['panel'], 'task': task, 'backbone': backbone,
               'arm': arm, 'examples': point['checkpoint']['examples'],
               'accuracy': cor['accuracy'], 'mcb': cor['mcb'],
               'top_label_brier': cor['brier'], 'multiclass_brier': metric.get('brier', {}).get('mean') if metric else None,
               'multiclass_n': metric.get('n') if metric else None,
               'source_summary': summary, 'native_provenance': native['provenance'],
               'metric_artifact': metric.get('provenance', {}).get('scored') if metric else None,
               'n': len(info['y']), 'n_groups': len(set(info['groups']))}
        if point.get('original_accuracy'):
            expected = point['original_accuracy']['ood_accuracy']
            if abs(expected - cor['accuracy']) > 1e-9:
                raise ValueError(f"Figure-4 accuracy changed: {point['id']} ({expected}, {cor['accuracy']})")
        points.append(row)
    shared_data = {}
    for task in ('clutrr', 'superclevr'):
        for backbone in ('qwen', 'gemma'):
            panel = [row for row in points if (row['task'], row['backbone']) == (task, backbone)]
            if not panel:
                continue
            common = set.intersection(*(set(data[row['id']]['ids']) for row in panel))
            if not common:
                raise ValueError(f'{task}/{backbone}: no common curve questions')
            for row in panel:
                source = data[row['id']]
                indices = [i for i, key in enumerate(source['ids']) if key in common]
                subset = {key: [source[key][i] for i in indices] if key in ('ids', 'groups')
                          else source[key][indices] for key in ('ids', 'groups', 'p', 'y', 'invalid')}
                subset['cal_p'] = source['cal_p'][indices] if source['cal_p'] is not None else None
                shared_data[row['id']] = subset
                panel_corp = corp(subset['p'], subset['y'])
                gated = subset['p'].copy(); gated[subset['invalid']] = 0.
                row['panel_shared_n'] = len(indices)
                row['panel_shared_accuracy'] = panel_corp['accuracy']
                row['panel_shared_mcb'] = panel_corp['mcb']
                row['panel_shared_failure_gated_mcb'] = corp(gated, subset['y'])['mcb']
                row['panel_shared_top_label_brier'] = panel_corp['brier']
                row['panel_shared_dev_mcb'] = (corp(subset['cal_p'], subset['y'])['mcb']
                                               if subset['cal_p'] is not None else None)
    matched = []
    for space in (r for r in points if r['arm'] == 'Soft'):
        for arm in ('SFT', 'GRPO'):
            candidates = [r for r in points if (r['task'], r['backbone'], r['arm']) ==
                          (space['task'], space['backbone'], arm)]
            if not candidates:
                continue
            choices = [(candidate, common_accuracy(shared_data[space['id']], shared_data[candidate['id']]))
                       for candidate in candidates]
            other, shared = min(choices, key=lambda choice: (
                abs(choice[1]['left_accuracy'] - choice[1]['right_accuracy']),
                choice[0]['examples'], choice[0]['id']))
            interval = _paired(shared_data[space['id']], shared_data[other['id']],
                               cfg['curve_bootstrap_replicates'], cfg['seed'])
            dev_interval = (_paired(shared_data[space['id']], shared_data[other['id']],
                                    cfg['curve_bootstrap_replicates'], cfg['seed'], mapped=True)
                            if shared_data[space['id']]['cal_p'] is not None and
                               shared_data[other['id']]['cal_p'] is not None else None)
            gated_interval = _paired(shared_data[space['id']], shared_data[other['id']],
                                     cfg['curve_bootstrap_replicates'], cfg['seed'], failure_gated=True)
            matched.append({'space_id': space['id'], 'other_id': other['id'],
                'task': space['task'], 'backbone': space['backbone'], 'other_arm': arm,
                'space_accuracy': shared['left_accuracy'], 'other_accuracy': shared['right_accuracy'],
                'accuracy_gap_abs': abs(shared['left_accuracy'] - shared['right_accuracy']),
                'paired_accuracy_n': shared['n'],
                'space_curve_accuracy': space['accuracy'], 'other_curve_accuracy': other['accuracy'],
                'space_multiclass_brier': space['multiclass_brier'],
                'other_multiclass_brier': other['multiclass_brier'],
                'space_mcb': space['panel_shared_mcb'], 'other_mcb': other['panel_shared_mcb'],
                'space_curve_mcb': space['mcb'], 'other_curve_mcb': other['mcb'],
                'paired_mcb_difference': interval,
                'space_dev_mcb': space['panel_shared_dev_mcb'],
                'other_dev_mcb': other['panel_shared_dev_mcb'],
                'paired_dev_mcb_difference': dev_interval,
                'space_failure_gated_mcb': space['panel_shared_failure_gated_mcb'],
                'other_failure_gated_mcb': other['panel_shared_failure_gated_mcb'],
                'paired_failure_gated_mcb_difference': gated_interval})
    _json(out / 'accuracy_matched_curves.json', {'points': points, 'matches': matched, 'missing': missing})
    _write_csv(out / 'accuracy_matched_points.csv', points)
    _write_csv(out / 'accuracy_matched_pairs.csv', matched)
    return points, matched, missing


def main(cfg, stage='all'):
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    if stage in ('all', 'endpoints'):
        endpoints, _, missing = collect_endpoints(cfg, out)
    else:
        cached = json.loads((out / 'full_pool_corp.json').read_text())
        endpoints, missing = cached['records'], cached['missing']
    if stage in ('all', 'curves'):
        curves, matched, curve_missing = collect_curves(cfg, out)
    else:
        cached = json.loads((out / 'accuracy_matched_curves.json').read_text())
        curves, matched, curve_missing = cached['points'], cached['matches'], cached['missing']
    _json(out / 'analysis_status.json', {'endpoints': len(endpoints), 'endpoint_missing': missing,
        'curve_points': len(curves), 'curve_missing': curve_missing, 'matched_pairs': len(matched),
        'config': cfg})
    print(json.dumps({'endpoints': len(endpoints), 'curve_points': len(curves),
                      'matches': len(matched), 'endpoint_missing': len(missing),
                      'curve_missing': len(curve_missing)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=('all', 'endpoints', 'curves'), default='all')
    args = parser.parse_args()
    main(json.loads(Path(args.config).read_text()), args.stage)
