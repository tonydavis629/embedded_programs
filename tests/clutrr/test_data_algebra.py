from __future__ import annotations

import pytest

from embedded_programs.clutrr.algebra import KinshipAlgebra, audit_proof_states, coverage_report
from embedded_programs.clutrr.program import hard_answer_set


def test_path_direction_and_sentence_pair_coverage(clutrr):
    train = clutrr["train"]
    hit_rate = sum(sum(row.edge_sentence_hits) for row in train) / sum(row.length for row in train)
    answer_sets = [hard_answer_set(row.edge_relations) for row in train]

    assert hit_rate >= 0.90
    assert all(row.target in answers for row, answers in zip(train, answer_sets))
    assert sum(len(answers) == 1 for answers in answer_sets) / len(train) >= 0.98


def test_generator_algebra_matches_proofs_and_covers_test(clutrr):
    algebra = KinshipAlgebra()
    audit = audit_proof_states(clutrr, derivation_splits=("train", "validation"))

    assert algebra.defined_pair_count == 64
    assert audit["instances"] == 17_092
    assert audit["distinct_observed_rules"] == 62
    assert audit["mismatches"] == 0
    assert audit["derivation_splits"] == ["train", "validation"]
    assert coverage_report(clutrr)["test"]["target_covered"] == len(clutrr["test"])
    with pytest.raises(ValueError, match="test proof states"):
        audit_proof_states(clutrr, derivation_splits=("train", "test"))
