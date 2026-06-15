"""
Unit tests for HardMatrixEngine.

Verifies that HardMatrixEngine produces the same answers as HornClauseEngine
both in the engine's native coordinate space (N_UNARY) and in the FactClassifier
coordinate space (MAX_PRED_SLOTS) that the model actually uses at inference time.
"""

import numpy as np
import pytest

from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine,
    PRED_INDEX,
    N_PRED,
    N_UNARY,
    _unary_dim_offset,
    _is_universal_unary,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
)
from embedded_programs.data.proofwriter import parse_proofwriter_record


PROBLEMS = [
    {
        "id": "hme_true_d1",
        "context": "Erin is young. If someone is young then they are red.",
        "question": "Erin is red.",
        "answer": "True",
        "depth": 1,
    },
    {
        "id": "hme_true_d2",
        "context": (
            "Erin is young. "
            "If someone is young then they are red. "
            "If someone is red then they are big."
        ),
        "question": "Erin is big.",
        "answer": "True",
        "depth": 2,
    },
    {
        "id": "hme_false_d1",
        "context": (
            "Erin is young. "
            "All red things are not young. "
            "If someone is young then they are red."
        ),
        "question": "Erin is not red.",
        "answer": "False",
        "depth": 1,
    },
    {
        "id": "hme_unknown_d0",
        "context": "Erin is young. Bob is red.",
        "question": "Erin is red.",
        "answer": "Unknown",
        "depth": 0,
    },
    {
        "id": "hme_multi_entity",
        "context": (
            "Erin is young. Bob is nice. "
            "If someone is young then they are red. "
            "If someone is nice then they are blue."
        ),
        "question": "Bob is blue.",
        "answer": "True",
        "depth": 1,
    },
]


ANSWER_MAP = {"True": 0, "False": 1, "Unknown": 2}


def _build_oracle_matrices(pw_problem):
    """Build truth table and rule matrices from a PWProblem, mirroring HornClauseEngine."""
    engine = HornClauseEngine()
    entities = engine._collect_entities(pw_problem)
    n_ent = len(entities)
    ent_idx = {name: i for i, name in enumerate(entities)}

    truth_table = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(truth_table, pw_problem.facts, ent_idx)

    universal_rules = [r for r in pw_problem.rules if _is_universal_unary(r)]
    W_rule, W_cons, thresholds = engine._build_rule_matrices(universal_rules)

    query = pw_problem.query
    if query.subject not in ent_idx or query.relation not in PRED_INDEX:
        return None
    q_ent = ent_idx[query.subject]
    q_pred = _unary_dim_offset(query.relation, query.negated)

    return truth_table, W_rule, W_cons, thresholds, q_ent, q_pred


def _build_oracle_factclassifier_matrices(pw_problem):
    """Build oracle inputs in FactClassifier coordinate space (MAX_ENTITY_SLOTS, 2*MAX_PRED_SLOTS).

    This is the format the model actually produces and feeds to HardMatrixEngine.
    """
    engine = HornClauseEngine()
    entities = engine._collect_entities(pw_problem)
    n_ent = len(entities)
    ent_idx = {name: i for i, name in enumerate(entities)}

    # Truth table: (MAX_ENTITY_SLOTS, 2*MAX_PRED_SLOTS)
    oracle_raw = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(oracle_raw, pw_problem.facts, ent_idx)
    tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS))
    tt[:n_ent, :N_PRED] = oracle_raw[:, :N_PRED]           # positive predicates
    tt[:n_ent, MAX_PRED_SLOTS:MAX_PRED_SLOTS + N_PRED] = oracle_raw[:, N_PRED:]  # negated predicates

    # Rules: (2*MAX_PRED_SLOTS, MAX_RULES) and (MAX_RULES, 2*MAX_PRED_SLOTS)
    universal_rules = [r for r in pw_problem.rules if _is_universal_unary(r)]
    W_rule = np.zeros((2 * MAX_PRED_SLOTS, MAX_RULES))
    W_cons = np.zeros((MAX_RULES, 2 * MAX_PRED_SLOTS))
    thresholds = np.zeros(MAX_RULES)

    for ri, rule in enumerate(universal_rules):
        if ri >= MAX_RULES:
            break
        for ant in rule.antecedents:
            dim = PRED_INDEX.get(ant.relation, -1)
            if dim < 0:
                continue
            if ant.negated:
                dim += MAX_PRED_SLOTS
            W_rule[dim, ri] = 1.0
        thresholds[ri] = len(rule.antecedents) - 0.5
        cons_dim = PRED_INDEX.get(rule.consequent.relation, -1)
        if cons_dim < 0:
            continue
        if rule.consequent.negated:
            cons_dim += MAX_PRED_SLOTS
        W_cons[ri, cons_dim] = 1.0

    # Query
    query = pw_problem.query
    if query.subject not in ent_idx or query.relation not in PRED_INDEX:
        return None
    q_ent = ent_idx[query.subject]
    q_pred = PRED_INDEX[query.relation]
    if query.negated:
        q_pred += MAX_PRED_SLOTS

    return tt, W_rule, W_cons, thresholds, q_ent, q_pred


class TestHardMatrixEngine:
    """Verify HardMatrixEngine matches HornClauseEngine on oracle inputs."""

    def test_all_problems_match(self):
        """Each problem's HardMatrixEngine answer matches HornClauseEngine.solve()."""
        hc_engine = HornClauseEngine()
        hm_engine = HardMatrixEngine()

        for record in PROBLEMS:
            pw = parse_proofwriter_record(record)
            hc_answer = hc_engine.solve(pw)

            oracle = _build_oracle_matrices(pw)
            if oracle is None:
                continue
            tt, W_rule, W_cons, thresholds, q_ent, q_pred = oracle

            hm_answer_idx = hm_engine.solve(tt, W_rule, W_cons, thresholds, q_ent, q_pred)
            hm_answer = ["True", "False", "Unknown"][hm_answer_idx]

            assert hm_answer == hc_answer, (
                f"Mismatch on {record['id']}: "
                f"HardMatrix={hm_answer}, HornClause={hc_answer}"
            )

    def test_matches_expected_labels(self):
        """Each problem's answer matches the expected label."""
        hm_engine = HardMatrixEngine()

        for record in PROBLEMS:
            pw = parse_proofwriter_record(record)
            oracle = _build_oracle_matrices(pw)
            if oracle is None:
                continue
            tt, W_rule, W_cons, thresholds, q_ent, q_pred = oracle
            hm_answer_idx = hm_engine.solve(tt, W_rule, W_cons, thresholds, q_ent, q_pred)
            expected_idx = ANSWER_MAP[record["answer"]]
            assert hm_answer_idx == expected_idx, (
                f"{record['id']}: got {hm_answer_idx}, expected {expected_idx} ({record['answer']})"
            )

    def test_empty_rules(self):
        """Engine handles problems with no rules (only facts)."""
        hm_engine = HardMatrixEngine()
        # One entity, one fact: "Erin is young"
        tt = np.zeros((1, N_UNARY))
        young_idx = PRED_INDEX["young"]
        tt[0, young_idx] = 1.0

        W_rule = np.zeros((N_UNARY, 0))
        W_cons = np.zeros((0, N_UNARY))
        thresholds = np.zeros(0)

        # Query: Erin is young -> True (0)
        assert hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, young_idx) == 0

        # Query: Erin is red -> Unknown (2)
        red_idx = PRED_INDEX["red"]
        assert hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, red_idx) == 2

    def test_fixpoint_convergence(self):
        """Engine converges in fewer than n_steps when the truth table stabilises."""
        hm_engine = HardMatrixEngine()
        record = PROBLEMS[1]  # depth-2 chain
        pw = parse_proofwriter_record(record)
        oracle = _build_oracle_matrices(pw)
        tt, W_rule, W_cons, thresholds, q_ent, q_pred = oracle

        # Should converge well within 10 steps for a depth-2 problem
        answer = hm_engine.solve(tt, W_rule, W_cons, thresholds, q_ent, q_pred, n_steps=10)
        assert answer == 0  # True


class TestHardMatrixEngineFactClassifierCoords:
    """Verify HardMatrixEngine works correctly in FactClassifier coordinate space.

    This is the format the model actually produces at inference time:
    truth_table is (MAX_ENTITY_SLOTS, 2*MAX_PRED_SLOTS),
    W_rule is (2*MAX_PRED_SLOTS, MAX_RULES), etc.
    """

    def test_all_problems_match_in_fc_coords(self):
        """Oracle inputs in FactClassifier coords produce correct answers."""
        hc_engine = HornClauseEngine()
        hm_engine = HardMatrixEngine()

        for record in PROBLEMS:
            pw = parse_proofwriter_record(record)
            hc_answer = hc_engine.solve(pw)
            expected_idx = ANSWER_MAP[hc_answer]

            oracle = _build_oracle_factclassifier_matrices(pw)
            if oracle is None:
                continue
            tt, W_rule, W_cons, thresholds, q_ent, q_pred = oracle

            hm_answer_idx = hm_engine.solve(tt, W_rule, W_cons, thresholds, q_ent, q_pred)
            assert hm_answer_idx == expected_idx, (
                f"{record['id']}: FC-coords got {['True','False','Unknown'][hm_answer_idx]}, "
                f"expected {hc_answer}"
            )

    def test_zero_rules_no_spurious_propagation(self):
        """With all-zero rule matrices, no facts propagate — only initial facts matter."""
        hm_engine = HardMatrixEngine()

        tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS))
        young_idx = PRED_INDEX["young"]
        tt[0, young_idx] = 1.0  # Erin is young

        W_rule = np.zeros((2 * MAX_PRED_SLOTS, MAX_RULES))
        W_cons = np.zeros((MAX_RULES, 2 * MAX_PRED_SLOTS))
        thresholds = np.zeros(MAX_RULES)

        # Query: Erin is young -> True
        assert hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, young_idx) == 0

        # Query: Erin is red -> Unknown (no rules to derive it)
        red_idx = PRED_INDEX["red"]
        assert hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, red_idx) == 2

    def test_dense_rules_cause_spurious_true(self):
        """Dense (random) rule matrices cause spurious True — documents the failure mode."""
        hm_engine = HardMatrixEngine()

        # Simple fact: Erin is young, query: Erin is red -> should be Unknown
        tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS))
        tt[0, PRED_INDEX["young"]] = 1.0

        # Dense rules: 50% of W_rule cells are 1 (simulating untrained model)
        rng = np.random.RandomState(42)
        W_rule = (rng.rand(2 * MAX_PRED_SLOTS, MAX_RULES) > 0.5).astype(np.float64)
        W_cons = (rng.rand(MAX_RULES, 2 * MAX_PRED_SLOTS) > 0.5).astype(np.float64)
        thresholds = np.full(MAX_RULES, 0.5)

        red_idx = PRED_INDEX["red"]
        answer = hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, red_idx)
        # With dense rules, everything fires and propagates -> True (0), not Unknown (2)
        # This documents the failure mode that untrained rule heads cause
        assert answer == 0, (
            "Dense rules should cause spurious True propagation — "
            "if this fails, the engine behavior changed"
        )

    def test_sparse_rules_no_spurious_propagation(self):
        """Sparse rule matrices (initialized with negative bias) don't cause spurious propagation."""
        hm_engine = HardMatrixEngine()

        tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS))
        tt[0, PRED_INDEX["young"]] = 1.0

        # Sparse rules: all zeros (simulating negative-bias initialization)
        W_rule = np.zeros((2 * MAX_PRED_SLOTS, MAX_RULES))
        W_cons = np.zeros((MAX_RULES, 2 * MAX_PRED_SLOTS))
        thresholds = np.full(MAX_RULES, 0.5)

        red_idx = PRED_INDEX["red"]
        answer = hm_engine.solve(tt, W_rule, W_cons, thresholds, 0, red_idx)
        assert answer == 2, "Sparse (all-zero) rules should not cause propagation"

    def test_proofwriter_validation_batch(self):
        """Verify on a batch of real ProofWriter problems in FC coords."""
        from embedded_programs.data.proofwriter import iter_proofwriter_records

        hc_engine = HornClauseEngine()
        hm_engine = HardMatrixEngine()
        correct = 0
        total = 0

        for record in iter_proofwriter_records("validation"):
            if total >= 100:
                break
            try:
                pw = parse_proofwriter_record(record)
            except ValueError:
                continue

            oracle = _build_oracle_factclassifier_matrices(pw)
            if oracle is None:
                continue

            tt, W_rule, W_cons, thresholds, q_ent, q_pred = oracle
            hc_answer = hc_engine.solve(pw)
            expected_idx = ANSWER_MAP[hc_answer]

            hm_answer_idx = hm_engine.solve(tt, W_rule, W_cons, thresholds, q_ent, q_pred)
            total += 1
            if hm_answer_idx == expected_idx:
                correct += 1

        assert total >= 50, f"Too few problems tested: {total}"
        assert correct == total, (
            f"HardMatrixEngine in FC coords: {correct}/{total} correct "
            f"({100*correct/total:.1f}%) — should be 100%"
        )
