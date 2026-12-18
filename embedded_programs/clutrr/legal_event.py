"""Probability that uncertain CLUTRR edges admit any legal derivation.

Unlike a sum over bracketings, each edge assignment is counted once. Best-first
enumeration gives a certified interval from the unvisited probability mass; it
is practical for the sharply concentrated edge beliefs used in the audit.
"""
from __future__ import annotations

from functools import lru_cache
import heapq
import math

import numpy as np

from embedded_programs.clutrr.algebra import KinshipAlgebra


class LegalAssignment:
    """Bitset CKY for existence of at least one fully defined bracketing."""

    def __init__(self):
        algebra = KinshipAlgebra()
        self.table = algebra.tensors['table'].tolist()
        self.invalid = algebra.invalid_index
        self.edge_to_state = algebra.tensors['edge_map'].argmax(-1).tolist()

    @lru_cache(maxsize=65536)
    def compose(self, left: int, right: int) -> int:
        out = 0
        a = left
        while a:
            bit = a & -a; i = bit.bit_length() - 1; a -= bit
            b = right
            while b:
                bit = b & -b; j = bit.bit_length() - 1; b -= bit
                result = self.table[i][j]
                if result != self.invalid:
                    out |= 1 << result
        return out

    @lru_cache(maxsize=200000)
    def legal(self, labels: tuple[int, ...]) -> bool:
        n = len(labels)
        spans = {(i, i + 1): 1 << self.edge_to_state[label]
                 for i, label in enumerate(labels)}
        for width in range(2, n + 1):
            for start in range(n - width + 1):
                end = start + width
                spans[start, end] = 0
                for split in range(start + 1, end):
                    spans[start, end] |= self.compose(spans[start, split], spans[split, end])
        return bool(spans[0, n])

    def answer_counts(self, labels: tuple[int, ...]) -> dict[int, int]:
        """Count legal bracketings by answer for one fixed edge assignment."""
        n = len(labels)
        spans = {(i, i + 1): {self.edge_to_state[label]: 1}
                 for i, label in enumerate(labels)}
        for width in range(2, n + 1):
            for start in range(n - width + 1):
                end = start + width
                out = {}
                for split in range(start + 1, end):
                    for left, left_count in spans[start, split].items():
                        for right, right_count in spans[split, end].items():
                            result = self.table[left][right]
                            if result != self.invalid:
                                out[result] = out.get(result, 0) + left_count * right_count
                spans[start, end] = out
        return spans[0, n]


_LEGAL = LegalAssignment()


def legal_event_probability(beliefs, *, tolerance=1e-7, max_assignments=100000,
                            answer_law=False):
    """Bound Pr[at least one legal derivation] under independent edge beliefs.

    Assignments are visited in descending probability. The total mass of all
    unvisited assignments bounds the answer regardless of their legality.
    """
    q = np.asarray(beliefs, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(_LEGAL.edge_to_state) or not np.isfinite(q).all() \
            or (q < 0).any() or tolerance < 0:
        raise ValueError('invalid edge belief law')
    row_sums = q.sum(-1)
    if (abs(row_sums - 1.) > 1e-4).any():
        raise ValueError('edge beliefs are not normalized')
    q = q / row_sums[:, None]
    order = np.argsort(-q, axis=1, kind='stable')
    ranked = np.take_along_axis(q, order, axis=1)
    start = (0,) * len(q)
    heap = [(-math.prod(ranked[i, 0] for i in range(len(q))), start)]
    seen = {start}
    covered = legal = 0.
    visited = 0
    first_legal = None
    answer_weights = np.zeros(len(_LEGAL.table)) if answer_law else None
    while heap and (1. - covered > tolerance):
        negative_weight, ranks = heapq.heappop(heap)
        weight = -negative_weight
        labels = tuple(int(order[i, k]) for i, k in enumerate(ranks))
        valid = _LEGAL.legal(labels)
        if first_legal is None:
            first_legal = valid
        legal += weight * valid
        if valid and answer_law:
            counts = _LEGAL.answer_counts(labels)
            total = sum(counts.values())
            if not total:
                raise AssertionError('existential chart and answer counts disagree')
            for answer, count in counts.items():
                answer_weights[answer] += weight * count / total
        covered += weight
        visited += 1
        if visited >= max_assignments and 1. - covered > tolerance:
            raise ValueError(f'unresolved legal-event tail: {1. - covered:.6g} after {visited} assignments')
        for i in range(len(q)):
            if ranks[i] + 1 >= q.shape[1]:
                continue
            neighbor = ranks[:i] + (ranks[i] + 1,) + ranks[i + 1:]
            if neighbor in seen:
                continue
            seen.add(neighbor)
            probability = math.prod(ranked[j, k] for j, k in enumerate(neighbor))
            if probability > 0.:
                heapq.heappush(heap, (-probability, neighbor))
    remaining = max(0., 1. - covered) if heap else 0.
    result = {'lower': float(legal), 'upper': float(min(1., legal + remaining)),
            'estimate': float(legal + remaining / 2),
            'remaining_mass_bound': float(remaining), 'assignments': visited,
            'mode_assignment_legal': bool(first_legal)}
    if answer_law:
        result['answer_law'] = (answer_weights / legal).tolist() if legal else None
        result['answer_law_total_variation_bound'] = float(remaining / (legal + remaining)) \
            if legal + remaining else 0.
    return result
