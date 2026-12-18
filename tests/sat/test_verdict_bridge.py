"""The parallel extractor's clauses_to_cnf -> DPLL bridge must agree with ground truth.

Behavior under test: given FAITHFUL per-condition literals (active/sign/coords), the bridge
(first-appearance numbering reused from the byte interpreter -> compiled DPLL) yields the
correct SAT/UNSAT verdict. This is the scored verdict path of the single-forward-pass
parallel model, exercised here on gold atoms (decoupled from the LM readout).
"""
import pytest
import torch

from embedded_programs.sat.program.dpll import DPLL
from embedded_programs.sat.reader.extractor import clause_to_target, clauses_to_cnf


@pytest.fixture(scope="module")
def dpll():
    return DPLL(n_max=130, m_max=130, k_max=9, d_max=5, max_steps=31)


def _verdict(dpll, clauses):
    """clauses: list of clause, each a list of (sign, coords) -> bool sat."""
    tgt = torch.stack([clause_to_target(cl) for cl in clauses]).unsqueeze(0)  # [1,M,K,5]
    reg = clauses_to_cnf(tgt[..., 0], tgt[..., 1], tgt[..., 2], tgt[..., 3], tgt[..., 4],
                         m_max=dpll.m_max, k_max=dpll.k_max)
    return bool(dpll.forward(reg)["sat_flag"][0])


def test_handbuilt_sat_and_unsat(dpll):
    a, b = (0, 0, 0), (1, 0, 0)
    assert _verdict(dpll, [[(1, a)]]) is True                       # x -> SAT
    assert _verdict(dpll, [[(1, a)], [(-1, a)]]) is False           # x AND ¬x -> UNSAT
    assert _verdict(dpll, [[(1, a), (1, b)]]) is True               # x OR y -> SAT
    # forced UNSAT core over {a,b}: (a∨b)(a∨¬b)(¬a∨b)(¬a∨¬b)
    core = [[(1, a), (1, b)], [(1, a), (-1, b)], [(-1, a), (1, b)], [(-1, a), (-1, b)]]
    assert _verdict(dpll, core) is False


def test_distinct_coords_become_distinct_vars(dpll):
    # three distinct atoms, each as its own unit clause -> all independently satisfiable
    atoms = [(0, 0, 0), (0, 1, 2), (3, 5, 1)]
    assert _verdict(dpll, [[(1, x)] for x in atoms]) is True
    # same atom positive and negative across clauses must collide to one variable -> UNSAT
    assert _verdict(dpll, [[(1, atoms[0])], [(-1, atoms[0])]]) is False
