"""Readout controls and argument-label diagnostics on exported SPACE argument beliefs.

Every readout here takes the adapter's beliefs and returns an answer (and, for votes, an
empirical answer law). Reference answers and gold argument labels only score the outputs.

CLUTRR uses the legal-composition chart of paper Eq. (legal_chart) on one edge labeling at a
time: `bracket_counts` counts, per answer, the binary bracketings whose every composition is
defined; the Commit readout answers the most counted answer of the argmax labeling. Legal MAP
replaces the sum over bracketings by a max (`legal_map`), takes the most probable labeling that
has at least one legal bracketing, and answers with the same counting rule on that labeling.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from embedded_programs.evaluation.stats import cluster_bootstrap_ci


# ---------------------------------------------------------------- CLUTRR chart

class ClutrrChart:
    """Discrete and max-product charts over the compiled 21-state composition table."""

    def __init__(self, algebra):
        self.table = algebra.table.numpy().astype(np.int64)             # [21, 21] -> state
        self.invalid = algebra.invalid_index
        self.edge_state = np.array([algebra.index[r] for r in algebra.edge_relations])
        self.states = len(algebra.relations)
        self.relations = algebra.relations
        left, right = np.nonzero(self.table != self.invalid)
        self.legal = (left, right, self.table[left, right])             # the defined compositions
        self.counts = lru_cache(maxsize=None)(self._counts)

    def _counts(self, labels: tuple[int, ...]) -> np.ndarray:
        """Legal bracketings of one edge labeling, per answer state (INVALID never counts)."""
        n, (left, right, out) = len(labels), self.legal
        span = {}
        for i, label in enumerate(labels):
            span[i, i + 1] = np.zeros(self.states)
            span[i, i + 1][self.edge_state[label]] = 1.
        for width in range(2, n + 1):
            for start in range(n - width + 1):
                end, total = start + width, np.zeros(self.states)
                for split in range(start + 1, end):
                    np.add.at(total, out, span[start, split][left] * span[split, end][right])
                span[start, end] = total
        return span[0, n]

    def answer(self, labels) -> int | None:
        """Commit semantics on one labeling: the answer with most legal bracketings, first on ties."""
        counts = self.counts(tuple(int(x) for x in labels))
        return int(counts.argmax()) if counts.sum() > 0 else None

    def _max_chart(self, beliefs: np.ndarray):
        """Max-product chart: per span and state, the log belief of the best legal sub-labeling.

        Each edge enters every bracketing once, so the product of edge beliefs does not depend on
        the bracketing: max over legal (labeling, bracketing) is max over legal labelings.
        """
        n, (left, right, out) = len(beliefs), self.legal
        logq = np.log(np.clip(beliefs, 1e-300, None))
        best, back = {}, {}
        for i in range(n):
            best[i, i + 1] = np.full(self.states, -np.inf)
            best[i, i + 1][self.edge_state] = logq[i]
            back[i, i + 1] = {int(self.edge_state[r]): r for r in range(len(self.edge_state))}
        for width in range(2, n + 1):
            for start in range(n - width + 1):
                end = start + width
                value, pointer = np.full(self.states, -np.inf), {}
                for split in range(start + 1, end):
                    score = best[start, split][left] + best[split, end][right]
                    for k in np.unique(out):
                        chosen = out == k
                        j = int(np.argmax(np.where(chosen, score, -np.inf)))
                        if score[j] > value[k]:
                            value[k], pointer[int(k)] = score[j], (split, int(left[j]), int(right[j]))
                best[start, end], back[start, end] = value, pointer
        return best, back

    def max_law(self, beliefs: np.ndarray) -> np.ndarray:
        """Answer law of the max-product readout: each answer scored by its single best legal
        labeling, normalized (all zeros when no labeling is legal)."""
        top = self._max_chart(beliefs)[0][0, len(beliefs)]
        if not np.isfinite(top).any():
            return np.zeros(self.states)
        weights = np.exp(top - top.max())
        return weights / weights.sum()

    def legal_map(self, beliefs: np.ndarray) -> tuple[int, ...] | None:
        """Most probable edge labeling with at least one legal bracketing."""
        n = len(beliefs)
        best, back = self._max_chart(beliefs)
        if not np.isfinite(best[0, n]).any():
            return None
        labels = [None] * n

        def unwind(start, end, state):
            if end == start + 1:
                labels[start] = back[start, end][state]
                return
            split, l, r = back[start, end][state]
            unwind(start, split, l)
            unwind(split, end, r)
        unwind(0, n, int(np.argmax(best[0, n])))
        return tuple(labels)


# ---------------------------------------------------------------- sampling

def vote(answers, rng, classes=None):
    """Majority vote over sampled answers (None = no legal answer); ties break uniformly at random.

    Returns (answer or None, vote share of the winner, empirical law over `classes` or None).
    """
    valid = [a for a in answers if a is not None]
    law = None
    if classes is not None:
        law = np.bincount(np.asarray(valid, dtype=np.int64), minlength=classes) / len(answers)
    if not valid:
        return None, 0., law
    values, counts = np.unique(valid, return_counts=True)
    top = values[counts == counts.max()]
    return int(rng.choice(top)), float(counts.max() / len(answers)), law


def sample_labelings(beliefs, samples, rng):
    """Independent draws per argument: beliefs [A, V] -> labels [samples, A]."""
    cumulative = np.cumsum(beliefs / beliefs.sum(-1, keepdims=True), -1)
    u = rng.random((samples, len(beliefs), 1))
    return np.minimum((u > cumulative[None]).sum(-1), beliefs.shape[-1] - 1)


# ---------------------------------------------------------------- scores

def entropy(beliefs, axis=-1):
    p = np.clip(beliefs, 1e-300, None)
    return -(np.where(beliefs > 0, beliefs * np.log(p), 0.)).sum(axis)


def auroc(scores, positives):
    """Probability a positive (answer error) scores above a negative; ties count one half."""
    scores, positives = np.asarray(scores, float), np.asarray(positives, bool)
    order = scores.argsort(kind='mergesort')
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # Average ranks over ties.
    _, start, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    for s, c in zip(start, counts):
        ranks[order[s:s + c]] = s + (c + 1) / 2
    n_pos, n_neg = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_interval(scores, positives, groups, *, n_boot, seed=0):
    """Percentile interval of the AUROC over resampled clusters."""
    scores, positives, groups = np.asarray(scores, float), np.asarray(positives, bool), np.asarray(groups)
    ids, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(ids))]
    rng, values = np.random.default_rng(seed), []
    for _ in range(n_boot):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(ids), len(ids))])
        if 0 < positives[rows].sum() < len(rows):
            values.append(auroc(scores[rows], positives[rows]))
    values = np.sort(values)
    return {'auroc': auroc(scores, positives), 'low': float(values[int(.025 * len(values))]),
            'high': float(values[min(len(values) - 1, int(.975 * len(values)))]), 'n': int(len(scores)),
            'errors': int(positives.sum())}


def difference(a, b, groups, *, n_boot, seed=0):
    """Paired cluster-bootstrap interval of mean(a) - mean(b) over the same items."""
    result = cluster_bootstrap_ci(a, b, groups, n_boot=n_boot, seed=seed)
    return {k: result[k] for k in ('mean', 'low', 'high', 'n', 'n_groups')}


def multiclass_brier(law, answer):
    """Sum over classes of (p - onehot)^2 for one item."""
    law = np.asarray(law, float)
    return float((law ** 2).sum() - 2 * law[answer] + 1)
