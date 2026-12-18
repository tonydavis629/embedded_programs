"""Validation-only speaker selection and paired uncertainty for frozen generations."""
from collections import defaultdict
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from embedded_programs.evaluation.paper_study.data import file_digest


def sample_public_rows(rows, *, examples, seed, minimum_length=0, maximum_length=None):
    """Order-independent hash sampling from public IDs; labels never enter selection."""
    rows = [r for r in rows if r.get('metadata', {}).get('length', 0) >= minimum_length]
    if maximum_length is not None:
        rows = [r for r in rows if r.get('metadata', {}).get('length', 0) <= maximum_length]
    return sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).digest())[:examples]


def generation_rows(pool, cfg):
    """Choose public inputs, including an explicit continuation of a frozen full pool."""
    if 'row_ids' in cfg:
        ids = cfg['row_ids']
        index = {r['id']: r for r in pool}
        if len(set(ids)) != len(ids) or not set(ids) <= index.keys():
            raise ValueError('generation IDs must be unique members of the public pool')
        return [index[i] for i in ids]
    if cfg.get('hash_sample'):
        return sample_public_rows(pool, examples=cfg['examples'], seed=cfg['seed'],
            minimum_length=cfg.get('minimum_length', 0), maximum_length=cfg.get('maximum_length'))
    return random.Random(cfg['seed']).sample(pool, min(cfg['examples'], len(pool)))


def replay_differences(previous, replay):
    """Require exact generated text, program answer and result-emission state for reuse."""
    from scripts.eval.result_tokens.adherence import has_result
    index = {r['id']: r for r in previous}
    return [r['id'] for r in replay if r['id'] not in index or any((
        r['spoken_answer'] != index[r['id']]['spoken_answer'],
        r['solver_answer'] != index[r['id']]['solver_answer'],
        has_result(r) != has_result(index[r['id']])))]


def merge_generations(ids, reused, fresh):
    """Merge disjoint frozen records in predeclared full-pool order, without answers."""
    rows = reused + fresh
    index = {r['id']: r for r in rows}
    if len(index) != len(rows) or set(index) != set(ids) or len(set(ids)) != len(ids):
        raise ValueError('generations must cover every full-pool ID exactly once')
    return [index[i] for i in ids]


def select_speaker(cell):
    """Select completed validation candidates and pin the winning weights and evidence."""
    from scripts.eval.result_tokens.adherence import adherence_metrics
    candidates = []
    for candidate in cell['rounds']:
        path = Path(candidate['validation_dir']) / 'summary.json'
        if not path.exists():
            continue
        result = next(r for r in json.loads(path.read_text())['results']
                      if r['run'] == candidate['training_dir'])
        metrics = adherence_metrics(result['records'], result['task'])
        candidates.append({'run': result['run'], 'validation_adherence': metrics['agreement'],
            'validation_n': metrics['n'], 'validation_result_n': metrics['n_with_token'],
            'validation_no_token_count': metrics['no_token_count'], 'metric_version': metrics['metric_version'], 'validation_artifact': str(path),
            'validation_sha256': file_digest(path),
            'speaker_sha256': file_digest(Path(result['run']) / 'readback.pt')})
    if not candidates:
        raise ValueError('no completed speaker-validation candidate')
    # Stable tie resolution keeps the first candidate; test artifacts are never read.
    return max(candidates, key=lambda c: c['validation_adherence'] if c['validation_adherence'] is not None else -1)


def paired_metrics(records, task, published_accuracy, direct_correct, *, replicates=2000, seed=0):
    """Bootstrap public groups jointly, with an emitted-result adherence denominator.

    Direct accuracy retains every frozen generation. Historical strict adherence
    and its fixed published-accuracy product are preserved only in the audit JSON.
    """
    from scripts.eval.result_tokens.adherence import answer_matches, has_result
    values = np.array([[answer_matches(r['spoken_answer'], r['solver_answer'], task),
                        correct, has_result(r)]
                       for r, correct in zip(records, direct_correct, strict=True)], dtype=float)
    values = np.column_stack((values, values[:, 0] * values[:, 2]))
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row.get('group', row['id'])].append(i)
    totals = np.array([values[idx].sum(0) for idx in groups.values()])
    counts = np.array([len(idx) for idx in groups.values()])
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, 3))
    for i in range(replicates):
        index = rng.integers(len(groups), size=len(groups))
        total = totals[index].sum(0)
        samples[i, :2] = total[:2] / counts[index].sum()
        samples[i, 2] = total[3] / total[2] if total[2] else np.nan
    point = values.mean(0)
    def interval(estimate, draws):
        draws = draws[np.isfinite(draws)]
        return {'estimate': float(estimate) if estimate is not None else None,
                'ci95': np.quantile(draws, [.025, .975]).tolist() if len(draws) else [None, None]}
    audit = {'published_task_accuracy': published_accuracy,
             'strict_adherence': interval(point[0], samples[:, 0]),
             'accuracy_product': interval(point[0]*published_accuracy, samples[:, 0]*published_accuracy),
             'product_minus_direct': interval(point[0]*published_accuracy-point[1],
                                              samples[:, 0]*published_accuracy-samples[:, 1]),
             'product_definition': 'published task accuracy times historical strict adherence'}
    low, high = audit['product_minus_direct']['ci95']
    audit['product_direct_disagreement'] = low > 0 or high < 0
    emitted = int(values[:, 2].sum())
    result = {'metric_version': 'emitted_result_v2', 'n': len(records), 'n_with_token': emitted,
              'no_token_count': len(records)-emitted, 'groups': len(groups),
              'bootstrap_replicates': replicates,
              'adherence_bootstrap_valid_replicates': int(np.isfinite(samples[:, 2]).sum()),
              'adherence': interval(values[:, 3].sum()/emitted if emitted else None, samples[:, 2]),
              'direct_accuracy': interval(point[1], samples[:, 1]), 'audit': audit}
    if task == 'superclevr' and all('solver_argmax_answer' in r for r in records):
        audit['legacy_argmax_adherence'] = sum(answer_matches(r['spoken_answer'], r['solver_argmax_answer'], task)
                                               for r in records) / len(records)
    return result
