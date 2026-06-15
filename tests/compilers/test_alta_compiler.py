import numpy as np
import pytest

from embedded_programs.compilers.alta import ALTAProgram


def _run_simple_program(program, initial_facts):
    model = program.compile()
    N = model.n_entities
    X = np.zeros((N, model.d_model))
    for i in range(N):
        X[i, i] = 1.0
    for entity_idx, dim in initial_facts:
        X[entity_idx, dim] = 1.0
    X_final, history, logs = model.forward(X)
    return X_final, logs, model


class TestImplication:
    def test_single_implication(self):
        p = ALTAProgram(["A", "B"])
        p.unary("P", "Q")
        p.implication("P", "Q")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        X[0, 0] = 1.0
        X[1, 1] = 1.0
        X[0, N] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, N + 1] > 0.5
        assert X_final[1, N + 1] < 0.5

    def test_implication_chain(self):
        p = ALTAProgram(["X"])
        p.unary("A", "B", "C")
        p.implication("A", "B")
        p.implication("B", "C")
        model = p.compile()
        X = np.zeros((1, model.d_model))
        X[0, 0] = 1.0
        X[0, 1] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, 2] > 0.5
        assert X_final[0, 3] > 0.5


class TestConjunction:
    def test_requires_all_antecedents(self):
        p = ALTAProgram(["A", "B"])
        p.unary("P", "Q", "R")
        p.conjunction(["P", "Q"], "R")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        X[0, N] = 1.0
        X[0, N + 1] = 1.0
        X[1, N] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, N + 2] > 0.5
        assert X_final[1, N + 2] < 0.5

    def test_conjunction_bias(self):
        p = ALTAProgram(["A"])
        p.unary("P", "Q", "R")
        p.conjunction(["P", "Q"], "R")
        model = p.compile()
        r_dim = 1 + 2
        assert model.mlp_bias[r_dim] == pytest.approx(-1.5)


class TestRelationCopy:
    def test_copies_relation(self):
        p = ALTAProgram(["A", "B"])
        p.unary()
        p.relation("R1", "R2")
        p.relation_copy("R1", "R2")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        r1_b_dim = N + 0 * N + 1
        X[0, r1_b_dim] = 1.0
        X_final, _, _ = model.forward(X)
        r2_b_dim = N + 1 * N + 1
        assert X_final[0, r2_b_dim] > 0.5


class TestTransitiveClosure:
    def test_three_entity_chain(self):
        p = ALTAProgram(["A", "B", "C"])
        p.unary()
        p.relation("R")
        p.transitive_closure("R")
        model = p.compile()
        N = 3
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        r_base = N
        X[0, r_base + 1] = 1.0
        X[1, r_base + 2] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, r_base + 2] > 0.5


class TestExistential:
    def test_existential_fires(self):
        p = ALTAProgram(["A", "B"])
        p.unary("Expert", "KnowsExpert")
        p.relation("Oversees")
        p.existential("Oversees", "Expert", "KnowsExpert")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        X[1, N] = 1.0
        oversees_b_dim = N + 2 + 1
        X[0, oversees_b_dim] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, N + 1] > 0.5

    def test_existential_does_not_fire_without_predicate(self):
        p = ALTAProgram(["A", "B"])
        p.unary("Expert", "KnowsExpert")
        p.relation("Oversees")
        p.existential("Oversees", "Expert", "KnowsExpert")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        oversees_b_dim = N + 2 + 1
        X[0, oversees_b_dim] = 1.0
        X_final, _, _ = model.forward(X)
        assert X_final[0, N + 1] < 0.5


class TestConvergence:
    def test_reaches_fixpoint(self):
        p = ALTAProgram(["A", "B", "C"])
        p.unary("P", "Q", "R")
        p.implication("P", "Q")
        p.implication("Q", "R")
        model = p.compile()
        N = 3
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        X[0, N] = 1.0
        X_final, history, logs = model.forward(X)
        assert len(logs) < model.max_iterations
        np.testing.assert_array_equal(history[-1], history[-2])

    def test_binarization(self):
        p = ALTAProgram(["A"])
        p.unary("P", "Q")
        p.implication("P", "Q")
        model = p.compile()
        X = np.zeros((1, model.d_model))
        X[0, 0] = 1.0
        X[0, 1] = 1.0
        X_final, _, _ = model.forward(X)
        non_pos = X_final[0, 1:]
        for val in non_pos:
            assert val == 0.0 or val == 1.0

    def test_empty_kb_no_facts(self):
        p = ALTAProgram(["A", "B"])
        p.unary("P", "Q", "R")
        p.implication("P", "Q")
        model = p.compile()
        N = 2
        X = np.zeros((N, model.d_model))
        for i in range(N):
            X[i, i] = 1.0
        X_final, _, _ = model.forward(X)
        assert np.all(X_final[:, N:] < 0.5)
