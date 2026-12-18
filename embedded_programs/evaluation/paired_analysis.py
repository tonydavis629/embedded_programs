"""Paired readout summaries from frozen correctness, with test groups and seeds separated."""
from statistics import mean, stdev

import numpy as np

from embedded_programs.evaluation.calibration import confidence_metrics
from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from embedded_programs.evaluation.confidence_analysis import paired_confidence_intervals


def paired_summary(seed_rows, *, modes=('soft', 'commit'), n_boot=10000, bootstrap_seed=0):
    """Average every declared training seed; resample test groups jointly across seeds.

    Intervals condition on the fitted seeds. Their variability is reported separately,
    never converted into extra independent test observations. Accuracies weight questions;
    each bootstrap draw includes every question of its sampled passage/image.
    """
    if len(modes) != 2 or len(set(modes)) != 2:
        raise ValueError('paired analysis requires two distinct modes')
    left, right = modes
    aligned, reference, groups, per_seed = {}, None, None, {}
    for seed, rows in seed_rows.items():
        pairs = {}
        for row in rows:
            key = (row['id'], row['readout'])
            if key in pairs:
                raise ValueError(f'duplicate frozen prediction: {seed}/{key}')
            pairs[key] = row
        ids = sorted({r['id'] for r in rows})
        expected = {(i, m) for i in ids for m in modes}
        if not ids or set(pairs) != expected or (reference is not None and ids != reference):
            raise ValueError('readout/seed pool mismatch')
        reference = ids
        local_groups = [pairs[i, left]['group'] for i in ids]
        if any(pairs[i, right]['group'] != g for i, g in zip(ids, local_groups)):
            raise ValueError('readout group mismatch')
        if groups is not None and groups != local_groups:
            raise ValueError('seed group mismatch')
        groups = local_groups
        aligned[seed] = pairs
        per_seed[seed] = {}
        for mode in modes:
            selected = [pairs[i, mode] for i in ids]
            per_seed[seed][mode] = confidence_metrics([r['conf'] for r in selected],
                                                     [r['correct'] for r in selected])
        per_seed[seed]['delta_acc'] = per_seed[seed][left]['acc'] - per_seed[seed][right]['acc']
        per_seed[seed][left + '_only_correct'] = sum(pairs[i, left]['correct'] and
                                                   not pairs[i, right]['correct'] for i in ids)
        per_seed[seed][right + '_only_correct'] = sum(pairs[i, right]['correct'] and
                                                    not pairs[i, left]['correct'] for i in ids)
    if not aligned:
        raise ValueError('no frozen seeds')
    metrics = ('acc', 'ece', 'brier')
    averages = {m: {k: mean(s[m][k] for s in per_seed.values()) for k in metrics}
                for m in modes}
    sd = lambda xs: stdev(xs) if len(per_seed) > 1 else None
    spread = {m: {k: sd([s[m][k] for s in per_seed.values()]) for k in metrics}
              for m in modes}
    spread['delta_acc'] = sd([s['delta_acc'] for s in per_seed.values()])
    for metric in ('ece', 'brier'):
        spread['delta_' + metric] = sd([s[left][metric] - s[right][metric] for s in per_seed.values()])
    correct = {m: np.mean([[pairs[i, m]['correct'] for i in reference]
                           for pairs in aligned.values()], axis=0) for m in modes}
    confidence, outcomes = (np.asarray([[[pairs[i, m][field] for i in reference]
        for m in modes] for pairs in aligned.values()], dtype=float) for field in ('conf', 'correct'))
    ci = lambda a, b: cluster_bootstrap_ci(a, b, groups, n_boot=n_boot, seed=bootstrap_seed)
    return {'n': len(reference), 'n_groups': len(set(groups)), 'n_seeds': len(per_seed),
            'mean': averages, 'seed_sd': spread, 'per_seed': per_seed,
            'accuracy_ci': {m: ci(correct[m], np.zeros(len(reference))) for m in correct},
            'delta_ci': ci(correct[left], correct[right]),
            'confidence_ci': paired_confidence_intervals(confidence, outcomes, groups,
                modes=modes, n_boot=n_boot, seed=bootstrap_seed),
            'uncertainty': {'n_boot': n_boot, 'seed': bootstrap_seed,
                'estimand': 'question accuracy averaged across all supplied fitted seeds',
                'resampling': 'whole test groups, aligned across readouts and fitted seeds',
                'training_seed_uncertainty': 'sample SD only; test intervals condition on these fitted seeds'},
            'confidence': 'raw supplied confidence; binary Brier (c-y)^2 and 10 equal-width ECE bins'}
