from __future__ import annotations

import itertools
import random

import pytest
import torch

from embedded_programs.sat.program import DPLL


def _brute_force_sat(clauses: list[list[int]], n_vars: int) -> bool:
    for values in itertools.product([False, True], repeat=n_vars):
        ok = True
        for clause in clauses:
            if not clause:
                ok = False
                break
            clause_ok = False
            for lit in clause:
                value = values[abs(lit) - 1]
                clause_ok = clause_ok or (value if lit > 0 else not value)
            ok = ok and clause_ok
        if ok:
            return True
    return True if not clauses else False


def _assignment_satisfies(clauses: list[list[int]], assignment: torch.Tensor) -> bool:
    values = assignment.cpu().tolist()
    for clause in clauses:
        if not clause:
            return False
        clause_ok = False
        for lit in clause:
            val = values[abs(lit) - 1]
            clause_ok = clause_ok or (val == 1 if lit > 0 else val == -1)
        if not clause_ok:
            return False
    return True


def test_empty_formula_is_satisfiable() -> None:
    solver = DPLL(n_max=8, m_max=4, k_max=3, d_max=8, max_steps=32)
    result = solver.solve_hard([], n_vars=3)

    assert result["sat"] is True
    assert result["unsat"] is False
    assert result["overflow"] is False


def test_empty_clause_is_unsatisfiable() -> None:
    solver = DPLL(n_max=8, m_max=4, k_max=3, d_max=8, max_steps=32)
    result = solver.solve_hard([[]], n_vars=2)

    assert result["sat"] is False
    assert result["unsat"] is True
    assert result["overflow"] is False


def test_unit_propagation_finds_forced_assignment() -> None:
    solver = DPLL(n_max=8, m_max=4, k_max=3, d_max=8, max_steps=32)
    clauses = [[1], [-1, 2]]
    result = solver.solve_hard(clauses, n_vars=2)

    assert result["sat"] is True
    assignment = result["assignment"]
    assert assignment[0] == 1
    assert assignment[1] == 1
    assert _assignment_satisfies(clauses, torch.tensor(assignment))


def test_pure_literal_elimination_runs_before_branching() -> None:
    solver = DPLL(n_max=8, m_max=4, k_max=3, d_max=8, max_steps=32)
    clauses = [[1, 2], [-1, 2]]
    result = solver.solve_hard(clauses, n_vars=2)

    assert result["sat"] is True
    assert result["assignment"][1] == 1
    assert _assignment_satisfies(clauses, torch.tensor(result["assignment"]))


def test_branching_solves_formula_without_initial_units_or_pures() -> None:
    solver = DPLL(n_max=8, m_max=8, k_max=3, d_max=8, max_steps=64)
    clauses = [[1, 2], [-1, 2], [1, -2]]
    result = solver.solve_hard(clauses, n_vars=2)

    assert result["sat"] is True
    assert result["overflow"] is False
    assert _assignment_satisfies(clauses, torch.tensor(result["assignment"]))
    assert result["nodes"] > 1


def test_contradictory_units_are_unsatisfiable() -> None:
    solver = DPLL(n_max=8, m_max=4, k_max=3, d_max=8, max_steps=32)
    result = solver.solve_hard([[1], [-1]], n_vars=1)

    assert result["sat"] is False
    assert result["unsat"] is True
    assert result["overflow"] is False


def test_overflow_is_reported_separately_from_sat_and_unsat() -> None:
    solver = DPLL(n_max=4, m_max=4, k_max=2, d_max=1, max_steps=16)
    result = solver.solve_hard([[1, 2], [-1, 2], [1, -2], [-1, -2]], n_vars=2)

    assert result["sat"] is False
    assert result["unsat"] is False
    assert result["overflow"] is True


def test_random_small_cnf_matches_brute_force() -> None:
    rng = random.Random(7)
    solver = DPLL(n_max=6, m_max=10, k_max=3, d_max=16, max_steps=256)

    for _ in range(60):
        n_vars = rng.randint(1, 5)
        n_clauses = rng.randint(0, 8)
        clauses: list[list[int]] = []
        for _ in range(n_clauses):
            width = rng.randint(0, 3)
            clause = []
            for _ in range(width):
                var = rng.randint(1, n_vars)
                sign = 1 if rng.random() < 0.5 else -1
                clause.append(sign * var)
            clauses.append(clause)

        result = solver.solve_hard(clauses, n_vars=n_vars)
        assert result["overflow"] is False, clauses
        assert result["sat"] == _brute_force_sat(clauses, n_vars), clauses
        if result["sat"]:
            assert _assignment_satisfies(clauses, torch.tensor(result["assignment"])), clauses


def test_core_has_no_trainable_parameters_and_cuda_parity_if_available() -> None:
    solver = DPLL(n_max=8, m_max=6, k_max=3, d_max=8, max_steps=64)
    assert list(solver.parameters()) == []
    assert list(solver.buffers())

    registers = solver.pack_cnf_batch(
        [[[1, 2], [-1, 2], [1, -2]], [[1], [-1]]],
        n_vars=[2, 1],
    )
    cpu_out = solver(registers)

    if not torch.cuda.is_available():
        return

    cuda_solver = solver.cuda()
    cuda_registers = {key: value.cuda() for key, value in registers.items()}
    cuda_out = cuda_solver(cuda_registers)

    for key in ("sat_flag", "unsat_flag", "overflow_flag", "assignment", "output_bank"):
        torch.testing.assert_close(cuda_out[key].cpu(), cpu_out[key])
