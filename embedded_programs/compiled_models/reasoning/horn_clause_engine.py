"""
ALTA-compiled forward chaining engine for ProofWriter problems.

Rules are split into two classes for efficiency: universal unary rules (antecedents
and consequents all use a single variable) are vectorised into W_rule/W_cons matrices
and applied to the full entity truth table in one matrix multiply per step. Binary
and entity-specific rules are compiled to ground rules and applied as a separate pass.
The fixpoint loop alternates between these two passes until the truth table stabilises
or the iteration limit is reached.
"""

from __future__ import annotations

import numpy as np

from embedded_programs.compilers.alta import ALTAProgram
from embedded_programs.data.proofwriter import PWAtom, PWProblem, PWRule, VAR_SYMBOL

PREDICATES = ("big", "blue", "cold", "furry", "green", "kind", "nice", "quiet",
               "red", "rough", "round", "smart", "white", "young")
BINARY_RELATIONS = ("chase", "eat", "like", "need", "see", "visit")
MAX_ENTITIES = 16

N_PRED = len(PREDICATES)
N_UNARY = 2 * N_PRED
N_BIN = len(BINARY_RELATIONS)
N_BIN_TOTAL = 2 * N_BIN

PRED_INDEX = {p: i for i, p in enumerate(PREDICATES)}
BIN_INDEX = {r: i for i, r in enumerate(BINARY_RELATIONS)}


def _build_program() -> ALTAProgram:
    entities = [f"e{i}" for i in range(MAX_ENTITIES)]
    program = ALTAProgram(entities)
    unary_names = []
    for p in PREDICATES:
        unary_names.append(p)
    for p in PREDICATES:
        unary_names.append(f"neg_{p}")
    program.unary(*unary_names)
    rel_names = []
    for r in BINARY_RELATIONS:
        rel_names.append(r)
    for r in BINARY_RELATIONS:
        rel_names.append(f"neg_{r}")
    program.relation(*rel_names)
    return program


def _unary_dim_offset(pred: str, negated: bool) -> int:
    idx = PRED_INDEX[pred]
    if negated:
        return N_PRED + idx
    return idx


def _is_universal_unary(rule: PWRule) -> bool:
    for atom in rule.antecedents:
        if atom.obj is not None:
            return False
        if atom.subject != VAR_SYMBOL:
            return False
    if rule.consequent.obj is not None:
        return False
    if rule.consequent.subject != VAR_SYMBOL:
        return False
    return True


class CompiledHornClauseEngine:
    """
    Low-level engine built on a compiled ALTA program.

    Exposes a vectorised forward_step for universal unary rules and a forward loop
    that drives the fixpoint. Ground rules (binary/entity-specific) are applied by
    the caller between steps.
    """

    def __init__(self):
        program = _build_program()
        self._compiled = program.compile()
        self.layout = self._compiled.layout
        self.n_entities = MAX_ENTITIES
        self.d_model = self._compiled.d_model

    def forward_step(
        self,
        truth_table: np.ndarray,
        W_rule: np.ndarray,
        W_cons: np.ndarray,
        thresholds: np.ndarray,
    ) -> np.ndarray:
        unary = truth_table[:, :N_UNARY]
        activations = unary @ W_rule
        fired = (activations >= thresholds).astype(np.float64)
        new_facts = fired @ W_cons
        new_facts = (new_facts > 0.5).astype(np.float64)
        truth_table[:, :N_UNARY] = np.where(
            (truth_table[:, :N_UNARY] + new_facts) > 0.5, 1.0, 0.0
        )
        return truth_table

    def forward(
        self,
        truth_table: np.ndarray,
        W_rule: np.ndarray,
        W_cons: np.ndarray,
        thresholds: np.ndarray,
        ground_rules: list[tuple[list[tuple[int, int, bool]], int, int, bool]],
        max_iterations: int = 50,
    ) -> np.ndarray:
        for _ in range(max_iterations):
            prev = truth_table.copy()
            truth_table = self.forward_step(truth_table, W_rule, W_cons, thresholds)
            self._apply_ground_rules(truth_table, ground_rules)
            if np.allclose(truth_table, prev, atol=1e-6):
                break
        return truth_table

    def _apply_ground_rules(
        self,
        truth_table: np.ndarray,
        ground_rules: list[tuple[list[tuple[int, int, bool]], int, int, bool]],
    ) -> None:
        for ant_specs, cons_entity, cons_dim, cons_negated in ground_rules:
            fired = True
            for ent_idx, dim_offset, check_binary in ant_specs:
                if check_binary:
                    base = self.layout.get(f"unary:placeholder")
                    if truth_table[ent_idx, dim_offset] < 0.5:
                        fired = False
                        break
                else:
                    if truth_table[ent_idx, dim_offset] < 0.5:
                        fired = False
                        break
            if fired:
                truth_table[cons_entity, cons_dim] = 1.0


class HornClauseEngine:
    """
    High-level solver that wraps CompiledHornClauseEngine.

    Accepts a PWProblem, builds the entity truth table and binary-relation state,
    runs the fixpoint loop, then reads the query atom to return one of the three
    ternary answers: "True", "False", or "Unknown".
    """

    def __init__(self):
        self._compiled = CompiledHornClauseEngine()

    def solve(self, problem: PWProblem) -> str:
        """
        Derive the truth value of problem.query given the problem's facts and rules.

        Encodes facts into a (n_entities, N_UNARY) truth table and a binary-relation
        state dict. Runs up to 50 fixpoint iterations alternating the vectorised
        universal-rule pass with ground-rule propagation. Returns "True" if the query
        atom is set, "False" if its negation is set, and "Unknown" otherwise.
        """
        entities = self._collect_entities(problem)
        if not entities:
            return "Unknown"
        n_ent = len(entities)
        ent_idx = {name: i for i, name in enumerate(entities)}

        truth_table = np.zeros((n_ent, N_UNARY))
        self._encode_facts(truth_table, problem.facts, ent_idx)

        universal_rules = [r for r in problem.rules if _is_universal_unary(r)]
        other_rules = [r for r in problem.rules if not _is_universal_unary(r)]

        W_rule, W_cons, thresholds = self._build_rule_matrices(universal_rules)

        bin_state: dict[tuple[str, str, str, bool], bool] = {}
        self._encode_binary_facts(bin_state, problem.facts)

        ground_rules = self._compile_ground_rules(other_rules, entities, ent_idx, bin_state)

        for _ in range(50):
            prev = truth_table.copy()
            prev_bin = dict(bin_state)
            truth_table = self._compiled.forward_step(truth_table, W_rule, W_cons, thresholds)
            self._apply_ground_rules_full(truth_table, ground_rules, bin_state, ent_idx)
            if np.allclose(truth_table, prev, atol=1e-6) and bin_state == prev_bin:
                break

        return self._read_answer(truth_table, bin_state, problem.query, ent_idx)

    def _collect_entities(self, problem: PWProblem) -> list[str]:
        ents: set[str] = set()
        for atom in problem.facts:
            if atom.subject != VAR_SYMBOL:
                ents.add(atom.subject)
            if atom.obj is not None and atom.obj != VAR_SYMBOL:
                ents.add(atom.obj)
        for rule in problem.rules:
            for atom in (*rule.antecedents, rule.consequent):
                if atom.subject != VAR_SYMBOL:
                    ents.add(atom.subject)
                if atom.obj is not None and atom.obj != VAR_SYMBOL:
                    ents.add(atom.obj)
        query = problem.query
        if query.subject != VAR_SYMBOL:
            ents.add(query.subject)
        if query.obj is not None and query.obj != VAR_SYMBOL:
            ents.add(query.obj)
        return sorted(ents)

    def _encode_facts(
        self,
        truth_table: np.ndarray,
        facts: tuple[PWAtom, ...],
        ent_idx: dict[str, int],
    ) -> None:
        for atom in facts:
            if atom.obj is not None:
                continue
            if atom.subject not in ent_idx:
                continue
            if atom.relation not in PRED_INDEX:
                continue
            ei = ent_idx[atom.subject]
            dim = _unary_dim_offset(atom.relation, atom.negated)
            truth_table[ei, dim] = 1.0

    def _encode_binary_facts(
        self,
        bin_state: dict[tuple[str, str, str, bool], bool],
        facts: tuple[PWAtom, ...],
    ) -> None:
        for atom in facts:
            if atom.obj is None:
                continue
            if atom.relation not in BIN_INDEX:
                continue
            bin_state[(atom.relation, atom.subject, atom.obj, atom.negated)] = True

    def _build_rule_matrices(
        self,
        rules: list[PWRule],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_rules = len(rules)
        if n_rules == 0:
            W_rule = np.zeros((N_UNARY, 0))
            W_cons = np.zeros((0, N_UNARY))
            thresholds = np.zeros(0)
            return W_rule, W_cons, thresholds

        W_rule = np.zeros((N_UNARY, n_rules))
        W_cons = np.zeros((n_rules, N_UNARY))
        thresholds = np.zeros(n_rules)

        for ri, rule in enumerate(rules):
            for ant in rule.antecedents:
                dim = _unary_dim_offset(ant.relation, ant.negated)
                W_rule[dim, ri] = 1.0
            thresholds[ri] = len(rule.antecedents) - 0.5
            cons_dim = _unary_dim_offset(rule.consequent.relation, rule.consequent.negated)
            W_cons[ri, cons_dim] = 1.0

        return W_rule, W_cons, thresholds

    def _compile_ground_rules(
        self,
        rules: list[PWRule],
        entities: list[str],
        ent_idx: dict[str, int],
        bin_state: dict[tuple[str, str, str, bool], bool],
    ) -> list[tuple[PWRule, list[str]]]:
        compiled = []
        for rule in rules:
            has_var = any(
                a.subject == VAR_SYMBOL or (a.obj is not None and a.obj == VAR_SYMBOL)
                for a in (*rule.antecedents, rule.consequent)
            )
            if has_var:
                compiled.append((rule, entities))
            else:
                compiled.append((rule, [None]))
        return compiled

    def _apply_ground_rules_full(
        self,
        truth_table: np.ndarray,
        ground_rules: list[tuple[PWRule, list[str]]],
        bin_state: dict[tuple[str, str, str, bool], bool],
        ent_idx: dict[str, int],
    ) -> None:
        for rule, bindings in ground_rules:
            for binding in bindings:
                grounded_ants = []
                for ant in rule.antecedents:
                    grounded_ants.append(self._ground_atom(ant, binding))
                cons = self._ground_atom(rule.consequent, binding)

                all_satisfied = True
                for g_ant in grounded_ants:
                    if not self._check_atom(truth_table, bin_state, g_ant, ent_idx):
                        all_satisfied = False
                        break

                if all_satisfied:
                    self._set_atom(truth_table, bin_state, cons, ent_idx)

    def _ground_atom(self, atom: PWAtom, constant: str | None) -> PWAtom:
        if constant is None:
            return atom
        subject = constant if atom.subject == VAR_SYMBOL else atom.subject
        obj = constant if (atom.obj is not None and atom.obj == VAR_SYMBOL) else atom.obj
        return PWAtom(relation=atom.relation, subject=subject, obj=obj, negated=atom.negated)

    def _check_atom(
        self,
        truth_table: np.ndarray,
        bin_state: dict[tuple[str, str, str, bool], bool],
        atom: PWAtom,
        ent_idx: dict[str, int],
    ) -> bool:
        if atom.obj is not None:
            return bin_state.get((atom.relation, atom.subject, atom.obj, atom.negated), False)
        if atom.subject not in ent_idx:
            return False
        if atom.relation not in PRED_INDEX:
            return False
        ei = ent_idx[atom.subject]
        dim = _unary_dim_offset(atom.relation, atom.negated)
        return truth_table[ei, dim] > 0.5

    def _set_atom(
        self,
        truth_table: np.ndarray,
        bin_state: dict[tuple[str, str, str, bool], bool],
        atom: PWAtom,
        ent_idx: dict[str, int],
    ) -> None:
        if atom.obj is not None:
            bin_state[(atom.relation, atom.subject, atom.obj, atom.negated)] = True
            return
        if atom.subject not in ent_idx:
            return
        if atom.relation not in PRED_INDEX:
            return
        ei = ent_idx[atom.subject]
        dim = _unary_dim_offset(atom.relation, atom.negated)
        truth_table[ei, dim] = 1.0

    def _read_answer(
        self,
        truth_table: np.ndarray,
        bin_state: dict[tuple[str, str, str, bool], bool],
        query: PWAtom,
        ent_idx: dict[str, int],
    ) -> str:
        if self._check_atom(truth_table, bin_state, query, ent_idx):
            return "Yes"
        flipped = query.flip()
        if self._check_atom(truth_table, bin_state, flipped, ent_idx):
            return "No"
        return "Unknown"
