"""Vertex-exactness gate for the soft DPLL clause-evaluation core.

The SAT analog of the arithmetic one-hot test: encode an integer partial assignment as a
one-hot 3-state distribution, run the soft (MLE) clause evaluator, and assert every field
equals the hard ``DPLL._clause_state`` boolean bit-for-bit. This is the correctness artifact
proving "one-hot assignment => exact hard DPLL evaluation" — the foundation for softening only
the *evaluation* layer while the search/branch/backtrack stays hard.
"""
from __future__ import annotations

import random

import torch

from embedded_programs.sat.program import DPLL
from embedded_programs.sat.program.soft_eval import SoftClauseState, assignment_to_soft


def _random_cnfs(rng: random.Random, count: int, *, max_vars=6, max_clauses=8, max_width=3):
    """Random CNFs (some with empty clauses) + their var counts, within DPLL register bounds."""
    cnfs, nvars = [], []
    for _ in range(count):
        nv = rng.randint(1, max_vars)
        cnf = []
        for _ in range(rng.randint(0, max_clauses)):
            width = rng.randint(0, max_width)  # 0 => empty clause (an active conflict clause)
            cnf.append([(1 if rng.random() < 0.5 else -1) * rng.randint(1, nv) for _ in range(width)])
        cnfs.append(cnf)
        nvars.append(nv)
    return cnfs, nvars


def test_soft_clause_state_reduces_to_hard_dpll() -> None:
    rng = random.Random(20260618)
    solver = DPLL(n_max=8, m_max=8, k_max=3, d_max=8, max_steps=16)
    cnfs, nvars = _random_cnfs(rng, 80)
    reg = solver.pack_cnf_batch(cnfs, n_vars=nvars)
    clauses, n_vars, n_clauses = reg["clauses"], reg["n_vars"], reg["n_clauses"]
    B, N = clauses.shape[0], solver.n_max

    n_sat = n_conflict = n_unit = 0
    for _ in range(25):
        assignment = torch.tensor(
            [[rng.choice([-1, 0, 1]) for _ in range(N)] for _ in range(B)], dtype=torch.int32
        )
        active = torch.arange(N).view(1, N) < n_vars.view(B, 1)
        assignment = torch.where(active, assignment, torch.zeros_like(assignment))  # inactive vars unset

        hard = solver._clause_state(clauses, assignment, n_vars, n_clauses)
        hard_unit = (
            hard["clause_active"] & ~hard["clause_satisfied"] & (hard["lit_unassigned"].sum(-1) == 1)
        )

        soft = SoftClauseState.from_assignment(clauses, assignment_to_soft(assignment), n_vars, n_clauses)

        assert torch.equal(soft.lit_satisfied, hard["lit_satisfied"].float())
        assert torch.equal(soft.lit_unassigned, hard["lit_unassigned"].float())
        assert torch.equal(soft.clause_active, hard["clause_active"].float())
        assert torch.equal(soft.clause_satisfied, hard["clause_satisfied"].float())
        assert torch.equal(soft.clause_conflict, hard["clause_conflict"].float())
        assert torch.equal(soft.unit_clause, hard_unit.float())
        assert torch.equal(soft.any_conflict, hard["any_conflict"].float())
        assert torch.equal(soft.all_satisfied, hard["all_satisfied"].float())

        n_sat += int(hard["clause_satisfied"].sum())
        n_conflict += int(hard["clause_conflict"].sum())
        n_unit += int(hard_unit.sum())

    # the assertions are only meaningful if all three regimes were actually exercised.
    assert n_sat > 0 and n_conflict > 0 and n_unit > 0, (n_sat, n_conflict, n_unit)


def test_dense_conflict_and_unit_are_exact_marginals() -> None:
    # The pre-certification form multiplied (1-sat)(1-unassigned) per literal — two factors
    # reading the same variable simplex — giving conflict 4/9 on this instance. The exact
    # multilinear form must give the true marginals: clause (x1) under uniform belief on x1:
    # P(conflict) = P(x1=-1) = 1/3, P(unit) = P(x1 unassigned) = 1/3, P(sat) = 1/3.
    solver = DPLL(n_max=4, m_max=2, k_max=2, d_max=4, max_steps=8)
    reg = solver.pack_cnf_batch([[[1]]], n_vars=[1])
    a = torch.zeros(1, solver.n_max, 3)
    a[0, 0] = torch.full((3,), 1 / 3)
    soft = SoftClauseState.from_assignment(reg["clauses"], a, reg["n_vars"], reg["n_clauses"])
    torch.testing.assert_close(soft.clause_satisfied[0, 0], torch.tensor(1 / 3))
    torch.testing.assert_close(soft.clause_conflict[0, 0], torch.tensor(1 / 3))
    torch.testing.assert_close(soft.unit_clause[0, 0], torch.tensor(1 / 3))


def test_dense_assignment_marginalizes_continuously() -> None:
    # A genuinely dense (non-vertex) assignment must give a soft, interior verdict — proving the
    # core marginalizes rather than thresholds. CNF: (x1) ; with P(x1=+1)=0.7 the single clause
    # is satisfied with prob 0.7 (not 0 or 1).
    solver = DPLL(n_max=4, m_max=2, k_max=2, d_max=4, max_steps=8)
    reg = solver.pack_cnf_batch([[[1]]], n_vars=[1])
    a = torch.zeros(1, solver.n_max, 3)
    a[0, 0] = torch.tensor([0.2, 0.1, 0.7])  # P(x1 = -1 / unassigned / +1)
    soft = SoftClauseState.from_assignment(reg["clauses"], a, reg["n_vars"], reg["n_clauses"])
    torch.testing.assert_close(soft.clause_satisfied[0, 0], torch.tensor(0.7))
    torch.testing.assert_close(soft.all_satisfied[0], torch.tensor(0.7))
