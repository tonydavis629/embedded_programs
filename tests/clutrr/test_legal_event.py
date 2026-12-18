import itertools
from pathlib import Path

import numpy as np
import pytest

from tests.resources import CLUTRR_RULES

if not all(Path(p).exists() for p in CLUTRR_RULES):   # legal_event compiles the algebra on import
    pytest.skip(f"needs {', '.join(CLUTRR_RULES)}", allow_module_level=True)

from embedded_programs.clutrr.algebra import EDGE_RELATIONS, INVALID, KinshipAlgebra
from embedded_programs.clutrr.program import hard_answer_set
from embedded_programs.clutrr.legal_event import _LEGAL, legal_event_probability


def test_one_legal_bracketing_is_a_certain_legal_event_for_one_hot_edges():
    algebra = KinshipAlgebra()
    labels = next(labels for labels in itertools.product(EDGE_RELATIONS, repeat=3)
                  if (algebra.compose(algebra.compose(labels[0], labels[1]), labels[2]) == INVALID)
                  != (algebra.compose(labels[0], algebra.compose(labels[1], labels[2])) == INVALID))
    q = np.zeros((3, len(EDGE_RELATIONS)))
    for i, label in enumerate(labels):
        q[i, algebra.edge_index[label]] = 1.
    result = legal_event_probability(q, tolerance=0.)
    assert result['lower'] == result['upper'] == 1.


def test_union_probability_matches_small_exact_enumeration():
    algebra = KinshipAlgebra()
    q = np.zeros((3, len(EDGE_RELATIONS)))
    q[:, :2] = [[.8, .2], [.3, .7], [.6, .4]]
    expected = sum(np.prod([q[i, label] for i, label in enumerate(labels)])
                   for labels in itertools.product((0, 1), repeat=3)
                   if hard_answer_set([EDGE_RELATIONS[label] for label in labels], algebra) - {INVALID})
    result = legal_event_probability(q, tolerance=0.)
    assert abs(result['lower'] - expected) < 1e-12
    assert abs(result['upper'] - expected) < 1e-12


def test_conditional_answer_law_counts_each_legal_assignment_once():
    algebra = KinshipAlgebra()
    q = np.zeros((3, len(EDGE_RELATIONS)))
    q[:, :2] = [[.8, .2], [.3, .7], [.6, .4]]

    def answer_counts(labels):
        def span(start, end):
            if end == start + 1:
                return [EDGE_RELATIONS[labels[start]]]
            return [algebra.compose(left, right)
                    for split in range(start + 1, end)
                    for left in span(start, split) for right in span(split, end)
                    if algebra.compose(left, right) != INVALID]
        return span(0, len(labels))

    expected = np.zeros(algebra.num_relations)
    legal = 0.
    for labels in itertools.product((0, 1), repeat=3):
        weight = np.prod([q[i, label] for i, label in enumerate(labels)])
        answers = answer_counts(labels)
        if answers:
            legal += weight
            for answer in answers:
                expected[algebra.index[answer]] += weight / len(answers)
    result = legal_event_probability(q, tolerance=0., answer_law=True)
    np.testing.assert_allclose(result['answer_law'], expected / legal, atol=1e-12)
    assert abs(result['lower'] - legal) < 1e-12


def test_answer_law_does_not_favor_an_assignment_with_more_legal_bracketings():
    algebra = KinshipAlgebra()
    q = np.zeros((3, len(EDGE_RELATIONS)))
    q[0, algebra.edge_index['brother']] = 1.
    q[1, algebra.edge_index['brother']] = .5
    q[1, algebra.edge_index['father']] = .5
    q[2, algebra.edge_index['daughter']] = 1.
    result = legal_event_probability(q, tolerance=0., answer_law=True)
    assert result['lower'] == result['upper'] == 1.
    assert result['answer_law'][algebra.index['sister']] == .5
    assert result['answer_law'][algebra.index['niece']] == .5


def test_union_probability_refuses_an_unresolved_large_tail():
    q = np.zeros((3, len(EDGE_RELATIONS)))
    q[:, :2] = .5
    with pytest.raises(ValueError, match='unresolved'):
        legal_event_probability(q, tolerance=1e-8, max_assignments=1)


def test_bitset_existence_agrees_with_reference_legal_derivations():
    rng = np.random.default_rng(14)
    algebra = KinshipAlgebra()
    for length in (3, 5, 8, 10):
        for _ in range(50):
            labels = tuple(int(v) for v in rng.integers(len(EDGE_RELATIONS), size=length))
            reference = bool(hard_answer_set([EDGE_RELATIONS[i] for i in labels], algebra) - {INVALID})
            assert _LEGAL.legal(labels) == reference
