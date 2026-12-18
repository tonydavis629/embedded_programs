"""Marginalize discrete reader hypotheses through the compiled SAT executor."""
import math

import pytest
import torch

from embedded_programs.sat.program import DPLL
from embedded_programs.sat.reader.extractor import clauses_to_cnf
from embedded_programs.sat.reader.verdict_marginal import (
    top_k_cnfs, verdict_marginal,
)


def margins(second_sign=(0., 1.)):
    return {"active": torch.ones(2, 1),
            "sign": torch.tensor([[[1., 0.]], [list(second_sign)]]),
            **{key: torch.ones(2, 1, 1) for key in ("c0", "c1", "c2")}}


def solver():
    return DPLL(n_max=3, m_max=4, k_max=2, d_max=3, max_steps=15)


@pytest.mark.parametrize("second_sign,expected", [((1., 0.), 1.), ((0., 1.), 0.)])
def test_onehot_has_one_cnf_and_reproduces_dpll(second_sign, expected):
    cnfs, logps = top_k_cnfs(margins(second_sign), 8)
    assert len(logps) == 1
    p_sat, committed, confidence, _ = verdict_marginal(cnfs, logps, solver())
    assert p_sat.item() == committed.item() == expected
    assert confidence.item() == 1


def test_two_hypotheses_with_opposite_verdicts():
    cnfs, logps = top_k_cnfs(margins((.6, .4)), 8)
    assert len(logps) == 2
    p_sat, committed, confidence, _ = verdict_marginal(cnfs, logps, solver())
    assert p_sat.item() == pytest.approx(.6)
    assert committed.item() == 1
    assert confidence.item() == pytest.approx(.6)


def test_binary_verdict_can_differ_from_modal_program():
    # The most likely program is UNSAT, but the other two programs are SAT.
    cnfs = {"clauses": torch.tensor([[[1], [-1]], [[1], [1]], [[1], [2]]]),
            "n_vars": torch.tensor([1, 1, 2]), "n_clauses": torch.tensor([2, 2, 2])}
    p_sat, committed, confidence, _ = verdict_marginal(cnfs, torch.tensor([.4, .35, .25]).log(), solver())
    assert p_sat.item() == pytest.approx(.6)
    assert committed.item() == 0
    assert confidence.item() == pytest.approx(.4)


def test_topk_matches_full_enumeration_probabilities():
    m = margins((.7, .3))
    m["active"] = torch.tensor([[.8], [.6]])
    _, logps = top_k_cnfs(m, 5)
    expected = sorted([a * b for a in (.8, .2) for b in (.6 * .7, .6 * .3, .4)], reverse=True)[:5]
    assert logps.exp().tolist() == pytest.approx(expected)
    assert logps[0].item() == pytest.approx(math.log(.8 * .6 * .7))


def test_inactive_coordinates_are_marginalized_before_the_beam():
    m = {"active": torch.zeros(2, 3), "sign": torch.full((2, 3, 2), .5),
         **{key: torch.full((2, 3, 4), .25) for key in ("c0", "c1", "c2")}}
    cnfs, logps = top_k_cnfs(m, 32)
    assert len(logps) == 1
    assert logps.exp().item() == 1
    assert cnfs["n_clauses"].item() == 0


@pytest.mark.parametrize("last_sign,expected_sat", [(0, True), (1, False)])
def test_missing_middle_condition_does_not_turn_into_empty_clause(last_sign, expected_sat):
    active = torch.tensor([[[1], [0], [1]]])
    zeros = torch.zeros_like(active)
    signs = torch.tensor([[[0], [0], [last_sign]]])
    reg = clauses_to_cnf(active, signs, zeros, zeros, zeros, m_max=4, k_max=2)
    result = solver()(reg)
    assert result["sat_flag"].item() is expected_sat


def test_overflow_is_not_counted_as_a_proved_unsat_verdict():
    class Exhausted:
        m_max, k_max, n_max = 2, 1, 3

        def __call__(self, cnfs):
            n = len(cnfs["clauses"])
            return {"sat_flag": torch.zeros(n, dtype=torch.bool),
                    "overflow_flag": torch.ones(n, dtype=torch.bool)}

    cnfs, logps = top_k_cnfs(margins(), 1)
    p_sat, committed, _, _ = verdict_marginal(cnfs, logps, Exhausted())
    assert torch.isnan(p_sat) and torch.isnan(committed)
