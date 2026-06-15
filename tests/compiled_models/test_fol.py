import numpy as np
import pytest

from embedded_programs.compiled_models.reasoning.fol import (
    UniversalFOLTransformer,
    encode_kb,
    extract_facts,
    standard_kb,
    symbolic_forward_chain,
    ENTITIES,
    N_ENTITIES,
    unary_dim,
    binary_dim,
)


@pytest.fixture
def standard_results(fol_transformer):
    X = standard_kb()
    X_final, history, logs = fol_transformer.forward(X)
    unary, binary = extract_facts(X_final)
    return unary, binary, history, logs


@pytest.fixture
def symbolic_results():
    unary_facts = {
        "Alice": ["Engineer", "Researcher"],
        "Bob": ["Engineer", "Researcher"],
        "Carlos": ["Engineer", "Researcher"],
        "Diana": ["Manager", "Director"],
        "Ethan": ["Manager", "Director"],
    }
    binary_facts = [("Alice", "Bob"), ("Bob", "Carlos"), ("Carlos", "Diana")]
    return symbolic_forward_chain(unary_facts, binary_facts)


class TestTransformerMatchesSymbolic:
    def test_unary_facts_match(self, standard_results, symbolic_results):
        t_unary, _, _, _ = standard_results
        s_unary, _, _ = symbolic_results
        for entity in ENTITIES.values():
            assert t_unary[entity] == s_unary[entity], f"Mismatch for {entity}"

    def test_oversees_relation_matches(self, standard_results, symbolic_results):
        _, t_binary, _, _ = standard_results
        _, s_binary, _ = symbolic_results
        assert t_binary["Oversees"] == s_binary["Oversees"]


class TestImplicationChains:
    def test_engineer_chain(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Alice", "Bob", "Carlos"]:
            for pred in ["Engineer", "Certified", "Employee", "Insured"]:
                assert pred in unary[entity], f"{entity} missing {pred}"

    def test_manager_chain(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Diana", "Ethan"]:
            for pred in ["Manager", "Certified", "Employee", "Insured"]:
                assert pred in unary[entity], f"{entity} missing {pred}"

    def test_researcher_chain(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Alice", "Bob", "Carlos"]:
            for pred in ["Researcher", "Analyst", "Expert"]:
                assert pred in unary[entity], f"{entity} missing {pred}"


class TestConjunction:
    def test_candidates(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Alice", "Bob", "Carlos"]:
            assert "Candidate" in unary[entity], f"{entity} should be Candidate"

    def test_non_candidates(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Diana", "Ethan"]:
            assert "Candidate" not in unary[entity], f"{entity} should not be Candidate"


class TestRelations:
    def test_mentors_copied_to_oversees(self, standard_results):
        _, binary, _, _ = standard_results
        for pair in [("Alice", "Bob"), ("Bob", "Carlos"), ("Carlos", "Diana")]:
            assert pair in binary["Oversees"]

    def test_transitive_oversees(self, standard_results):
        _, binary, _, _ = standard_results
        assert ("Alice", "Carlos") in binary["Oversees"]
        assert ("Alice", "Diana") in binary["Oversees"]
        assert ("Bob", "Diana") in binary["Oversees"]


class TestExistential:
    def test_knows_expert(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Alice", "Bob"]:
            assert "KnowsExpert" in unary[entity], f"{entity} should KnowsExpert"

    def test_no_knows_expert(self, standard_results):
        unary, _, _, _ = standard_results
        for entity in ["Carlos", "Diana", "Ethan"]:
            assert "KnowsExpert" not in unary[entity], f"{entity} should not have KnowsExpert"


class TestConvergence:
    def test_reaches_fixpoint(self, standard_results):
        _, _, history, logs = standard_results
        assert len(logs) < 50
        np.testing.assert_array_equal(history[-1], history[-2])

    def test_monotonic(self, standard_results):
        _, _, _, logs = standard_results
        for log in logs:
            assert log["n_new"] >= 0


class TestEncoding:
    def test_position_identity(self):
        X = standard_kb()
        for i in range(N_ENTITIES):
            assert X[i, i] == 1.0

    def test_empty_kb_no_derived_facts(self, fol_transformer):
        X = np.zeros((N_ENTITIES, 26))
        for i in range(N_ENTITIES):
            X[i, i] = 1.0
        X_final, _, _ = fol_transformer.forward(X)
        unary, binary = extract_facts(X_final)
        for entity in ENTITIES.values():
            assert len(unary[entity]) == 0
        assert len(binary["Oversees"]) == 0
        assert len(binary["Mentors"]) == 0
