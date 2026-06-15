"""
Boolean constraint propagation (BCP) engine for CNF reasoning problems.

Unlike the Horn clause engine, which forward-chains over an entity-predicate truth
table, this engine operates on a flat variable state vector and processes arbitrary
CNF clauses via unit propagation. A clause with exactly one unset positive literal
fires and sets that literal. Fixpoint iteration is used because a single pass may
not propagate all forced assignments.
"""

from __future__ import annotations

import numpy as np

from embedded_programs.compilers.alta import ALTAProgram
from embedded_programs.data.reasoning import ReasoningProblem

MAX_ENTITY_SLOTS = 16
MAX_PRED_SLOTS = 32
MAX_REL_SLOTS = 8


def _build_program() -> ALTAProgram:
    entities = [f"e{i}" for i in range(MAX_ENTITY_SLOTS)]
    program = ALTAProgram(entities)
    unary_names = []
    for i in range(MAX_PRED_SLOTS):
        unary_names.append(f"pos_{i}")
    for i in range(MAX_PRED_SLOTS):
        unary_names.append(f"neg_{i}")
    program.unary(*unary_names)
    rel_names = []
    for i in range(MAX_REL_SLOTS):
        rel_names.append(f"rel_{i}")
    for i in range(MAX_REL_SLOTS):
        rel_names.append(f"neg_rel_{i}")
    program.relation(*rel_names)
    return program


class CompiledBCPEngine:
    """
    Low-level unit propagation engine built on a compiled ALTA program.

    Processes a list of CNF clauses against a flat boolean state vector; each call
    to forward_step performs one complete pass over all clauses and propagates any
    unit implications found.
    """

    def __init__(self):
        program = _build_program()
        self._compiled = program.compile()
        self.layout = self._compiled.layout
        self.n_entities = MAX_ENTITY_SLOTS
        self.d_model = self._compiled.d_model

    def forward_step(
        self,
        state: np.ndarray,
        clause_matrix: list[tuple[tuple[int, bool], ...]],
    ) -> np.ndarray:
        """
        Apply one unit-propagation pass over all CNF clauses.

        For each clause, scans literals to check whether the clause is already
        satisfied (a positive literal whose variable is true) or has exactly one
        unresolved positive literal. In the unit case, the forced variable is set
        to 1.0. Negative literal implications are not propagated in this
        implementation; only positive unit consequences are asserted.
        """
        for clause in clause_matrix:
            unresolved_literal = None
            n_unresolved = 0
            clause_satisfied = False
            for var_idx, polarity in clause:
                val = state[var_idx]
                if polarity:
                    if val > 0.5:
                        clause_satisfied = True
                        break
                    else:
                        n_unresolved += 1
                        unresolved_literal = (var_idx, True)
                else:
                    if val > 0.5:
                        pass
                    else:
                        n_unresolved += 1
                        unresolved_literal = (var_idx, False)
            if clause_satisfied:
                continue
            if n_unresolved == 1 and unresolved_literal is not None:
                vidx, pos = unresolved_literal
                if pos:
                    state[vidx] = 1.0
        return state

    def forward(
        self,
        state: np.ndarray,
        clause_matrix: list[tuple[tuple[int, bool], ...]],
        max_iterations: int = 50,
    ) -> np.ndarray:
        for _ in range(max_iterations):
            prev = state.copy()
            state = self.forward_step(state, clause_matrix)
            if np.allclose(state, prev, atol=1e-6):
                break
        return state


class BCPEngine:
    """
    High-level solver that wraps CompiledBCPEngine.

    Accepts a ReasoningProblem with a CNF clause list and an initial set of true
    variables, runs the BCP fixpoint, then resolves the query variable to one of
    "True", "False", or "Unknown".
    """

    def __init__(self):
        self._compiled = CompiledBCPEngine()

    def solve(self, problem: ReasoningProblem) -> str:
        n_vars = len(problem.variables)
        if n_vars == 0:
            return "Unknown"

        state = np.zeros(n_vars)
        for vi in problem.initial_true:
            if vi < n_vars:
                state[vi] = 1.0

        clause_list = [clause for clause in problem.clauses]
        state = self._compiled.forward(state, clause_list)

        qv = problem.query_var
        qv_opp = problem.query_var_opposite
        if qv >= n_vars:
            return "Unknown"
        if state[qv] > 0.5:
            return "True"
        if qv_opp < n_vars and state[qv_opp] > 0.5:
            return "False"
        return "Unknown"
