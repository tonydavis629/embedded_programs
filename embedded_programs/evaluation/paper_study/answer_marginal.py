"""Unnormalized answer mass from distinct completed calls, with residual-mass bounds."""
from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal

from embedded_programs.evaluation.calibration import log_loss


def answer_law(row, *, task, support=None):
    """Complete a public answer law, merging numeric aliases and retaining failure.

    SAT Commit is the hard verdict's point forecast. Its recorded formula
    confidence is not an answer probability and is not used here.
    """
    if 'probs' in row:
        values, probabilities = row.get('answer_support', support), row['probs']
    elif task == 'sat':
        if row['pred'] is None:
            values, probabilities = [], []
        elif row['readout'] == 'soft':
            p = min(1., max(0., row['p_sat']))
            values, probabilities = [False, True], [1. - p, p]
        else:
            values, probabilities = [row['pred']], [1.]
    else:
        raise ValueError('a top confidence does not identify the answer law')
    masses, failure = {}, row.get('failure_p', 0.)
    for answer, p in zip(values, probabilities, strict=True):
        if not math.isfinite(p) or p < -1e-6:
            raise ValueError('invalid answer probability')
        p = max(0., p)
        if answer is None:
            failure += p
        else:
            key = Decimal(str(answer)) if task == 'gsm8k' else answer
            masses[key] = masses.get(key, 0.) + p
    total = math.fsum([failure, *masses.values()])
    if total > 1. + 1e-5:
        raise ValueError(f'answer law exceeds unit mass: {total}')
    failure += max(0., 1. - total)
    return row | {'answer_support': [str(a) if isinstance(a, Decimal) else a for a in masses],
                  'probs': list(masses.values()), 'failure_p': failure}


def shared_calls(call_sets):
    """Union token sequences from public proposals, never their reference outcomes."""
    unique = {}
    for calls in call_sets:
        for call in calls:
            key = tuple(call['tokens'])
            if key in unique and unique[key]['pred'] != call['pred']:
                raise ValueError('identical calls have different execution results')
            unique[key] = {'tokens': list(key), 'pred': call['pred']}
    return [unique[key] for key in sorted(unique)]


def sample_counts(predictions):
    """Count independent draws, including repeated calls and the failure outcome."""
    counts = Counter(predictions)
    failure = counts.pop(None, 0)
    return {'pred': max(counts, key=counts.get) if counts else None,
            'answer_support': list(counts), 'answer_counts': list(counts.values()),
            'sample_count': len(predictions), 'failure_count': failure}


def sample_brier(scored, *, conditional=False):
    """Unbiased multicategory Brier estimator for a fixed number of IID samples.

    Conditional scores require at least two valid draws. Return missing rather
    than inventing a distribution or silently dropping that question.
    """
    counts = scored['answer_counts'] + ([] if conditional else [scored['failure_count']])
    n = sum(counts)
    if n < 2:
        return None
    return 1. - 2. * scored['observed_count'] / n + sum(c * (c - 1) for c in counts) / (n * (n - 1))


def distribution_brier(scored):
    """Brier score of a complete law; failure is an ordinary wrong outcome."""
    return 1. - 2. * scored['observed_probability'] + sum(p * p for p in scored['probs']) + scored.get('failure_p', 0.) ** 2


def discovered_law(calls, *, minimum_probability=False):
    """Aggregate disjoint terminal token sequences, retaining invalid-call mass.

    Repeated samples discover no new mass. The first probability of each sequence
    is retained; duplicate-score spread records floating-point batch variation.
    ``minimum_probability`` is an empirical numerical-sensitivity check.
    """
    unique, ranges = {}, {}
    for call in calls:
        key = tuple(call['tokens'])
        unique.setdefault(key, call)
        low, high = ranges.get(key, (call['log_probability'], call['log_probability']))
        ranges[key] = (min(low, call['log_probability']), max(high, call['log_probability']))
    ordered = sorted(unique)
    if any(b[:len(a)] == a for a, b in zip(ordered, ordered[1:])):
        raise ValueError('sampled sequences overlap as prefixes')
    masses, failure = {}, 0.
    for key, call in unique.items():
        p = math.exp(ranges[key][0] if minimum_probability else call['log_probability'])
        if call['pred'] is None:
            failure += p
        else:
            masses[call['pred']] = masses.get(call['pred'], 0.) + p
    total = math.fsum([failure, *masses.values()])
    if total > 1. + 1e-5:
        raise ValueError(f'discovered mass exceeds one: {total}')
    return {'answer_support': list(masses), 'probs': list(masses.values()),
            'pred': max(masses, key=masses.get) if masses else None,
            'failure_p': failure, 'unexplored_probability': max(0., 1. - total),
            'unique_sequences': len(unique), 'samples': len(calls),
            'max_duplicate_log_probability_spread': max((hi - lo for lo, hi in ranges.values()), default=0.),
            'recorded_probability_variation': sum(math.exp(hi) - math.exp(lo) for lo, hi in ranges.values())}


def nll_bounds(scored, *, clip=0.):
    """Use only sufficient statistics exported after frozen-prediction scoring."""
    observed = [r['observed_probability'] for r in scored]
    possible = [min(1., r['observed_probability'] + r['unexplored_probability']) for r in scored]
    return {'lower': log_loss(possible, clip=clip), 'upper': log_loss(observed, clip=clip),
            'zero_discovered_correct': sum(p == 0 for p in observed),
            'mean_unexplored_probability': sum(r['unexplored_probability'] for r in scored) / len(scored)}


def conditional_bounds(scored):
    """Secondary bounds if the baseline law is conditioned on producing a valid answer."""
    # Known failed sequences cannot enter the denominator; unexplored sequences
    # can all be valid, and all can yield the observed answer at the upper extreme.
    if any(r['failure_p'] >= 1. for r in scored):
        return {'status': 'undefined for a fully failed law'}
    lower_p = [min(1., r['observed_probability'] / (1. - r['failure_p'])) for r in scored]
    upper_p = [min(1., (r['observed_probability'] + r['unexplored_probability']) /
                   (1. - r['failure_p'])) for r in scored]
    return {'lower': log_loss(upper_p), 'upper': log_loss(lower_p)}


def loss_summary(probabilities, clips):
    """Keep infinite losses visible; floors are explicitly separate diagnostics."""
    if any(not math.isfinite(p) or p < -1e-6 or p > 1 + 1e-6 for p in probabilities):
        raise ValueError('invalid probability in frozen output')
    probabilities = [min(1., max(0., p)) for p in probabilities]
    return {'exact': log_loss(probabilities), 'zero_probability_count': probabilities.count(0.),
            'clipped': {str(clip): log_loss(probabilities, clip=clip) for clip in clips}}


def fmt(value):
    return '∞' if math.isinf(value) else f'{value:.3f}'


def interval(values):
    return f"[{fmt(values['lower'])}, {fmt(values['upper'])}]"


def entry_for(summary, examples):
    """The evaluation entry of a checkpoint-evaluation summary at ``examples`` presentations."""
    entries = summary['evaluations']
    return next(e for e in entries if e['checkpoint']['examples'] == examples) if examples else entries[0]
