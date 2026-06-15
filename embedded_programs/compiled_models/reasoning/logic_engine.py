"""
Per-problem vocabulary solver for generalized logic reasoning.

Unlike HornClauseEngine which uses a fixed global vocabulary of 14 unary
predicates and 6 binary relations, LogicEngine discovers predicates and
entities per-problem at runtime. This enables training on both ProofWriter
and FOLIO (and future datasets) with a single pipeline.

The downstream inference infrastructure (soft_bcp_engine.py, slot_encoder.py)
is already vocabulary-agnostic — it works with generic slot indices. Only the
vocabulary-to-slot mapping layer is generalized here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    _is_universal_unary,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
)
from embedded_programs.data.proofwriter import PWAtom, PWProblem, PWRule, VAR_SYMBOL


@dataclass(frozen=True)
class ProblemVocab:
    """Per-problem vocabulary mapping discovered from atoms in facts/rules/query."""
    predicates: tuple[str, ...]       # unique unary predicates, sorted
    pred_index: dict[str, int]        # name -> slot 0..n-1
    relations: tuple[str, ...]        # unique binary relations, sorted
    bin_index: dict[str, int]         # name -> index
    entities: tuple[str, ...]         # entity names, sorted
    ent_index: dict[str, int]         # name -> index


class LogicEngine:
    """
    High-level solver with per-problem vocabulary.

    Same forward-chaining algorithm as HornClauseEngine but uses per-problem
    vocab instead of global PRED_INDEX / BIN_INDEX. Produces identical answers
    to HornClauseEngine on ProofWriter problems (where sorted predicates match
    the alphabetical order of PREDICATES).
    """

    def build_vocab(self, problem: PWProblem) -> ProblemVocab:
        """Scan all atoms in facts/rules/query, build per-problem mappings."""
        preds: set[str] = set()
        rels: set[str] = set()
        ents: set[str] = set()

        def _scan_atom(atom: PWAtom) -> None:
            if atom.obj is not None:
                rels.add(atom.relation)
                if atom.subject != VAR_SYMBOL:
                    ents.add(atom.subject)
                if atom.obj != VAR_SYMBOL:
                    ents.add(atom.obj)
            else:
                preds.add(atom.relation)
                if atom.subject != VAR_SYMBOL:
                    ents.add(atom.subject)

        for atom in problem.facts:
            _scan_atom(atom)
        for rule in problem.rules:
            for ant in rule.antecedents:
                _scan_atom(ant)
            _scan_atom(rule.consequent)
        _scan_atom(problem.query)

        sorted_preds = tuple(sorted(preds))
        sorted_rels = tuple(sorted(rels))
        sorted_ents = tuple(sorted(ents))

        return ProblemVocab(
            predicates=sorted_preds,
            pred_index={p: i for i, p in enumerate(sorted_preds)},
            relations=sorted_rels,
            bin_index={r: i for i, r in enumerate(sorted_rels)},
            entities=sorted_ents,
            ent_index={e: i for i, e in enumerate(sorted_ents)},
        )

    def solve(self, problem: PWProblem) -> str:
        """Derive truth value of problem.query given facts and rules."""
        vocab = self.build_vocab(problem)
        if not vocab.entities:
            return "Unknown"

        n_ent = len(vocab.entities)
        n_pred = len(vocab.predicates)
        n_unary = 2 * n_pred

        truth_table = np.zeros((n_ent, n_unary))
        self._encode_facts(truth_table, problem.facts, vocab)

        bin_state: dict[tuple[str, str, str, bool], bool] = {}
        self._encode_binary_facts(bin_state, problem.facts, vocab)

        universal_rules = [r for r in problem.rules if _is_universal_unary(r)]
        other_rules = [r for r in problem.rules if not _is_universal_unary(r)]

        W_rule, W_cons, thresholds = self._build_rule_matrices(universal_rules, vocab)
        ground_rules = self._compile_ground_rules(other_rules, vocab)

        for _ in range(50):
            prev = truth_table.copy()
            prev_bin = dict(bin_state)
            truth_table = self._forward_step(truth_table, W_rule, W_cons, thresholds, n_unary)
            self._apply_ground_rules_full(truth_table, ground_rules, bin_state, vocab)
            if np.allclose(truth_table, prev, atol=1e-6) and bin_state == prev_bin:
                break

        return self._read_answer(truth_table, bin_state, problem.query, vocab)

    def _unary_dim_offset(self, pred: str, negated: bool, vocab: ProblemVocab) -> int:
        idx = vocab.pred_index[pred]
        if negated:
            return len(vocab.predicates) + idx
        return idx

    def _forward_step(
        self,
        truth_table: np.ndarray,
        W_rule: np.ndarray,
        W_cons: np.ndarray,
        thresholds: np.ndarray,
        n_unary: int,
    ) -> np.ndarray:
        unary = truth_table[:, :n_unary]
        activations = unary @ W_rule
        fired = (activations >= thresholds).astype(np.float64)
        new_facts = fired @ W_cons
        new_facts = (new_facts > 0.5).astype(np.float64)
        truth_table[:, :n_unary] = np.where(
            (truth_table[:, :n_unary] + new_facts) > 0.5, 1.0, 0.0
        )
        return truth_table

    def _encode_facts(
        self,
        truth_table: np.ndarray,
        facts: tuple[PWAtom, ...],
        vocab: ProblemVocab,
    ) -> None:
        for atom in facts:
            if atom.obj is not None:
                continue
            if atom.subject not in vocab.ent_index:
                continue
            if atom.relation not in vocab.pred_index:
                continue
            ei = vocab.ent_index[atom.subject]
            dim = self._unary_dim_offset(atom.relation, atom.negated, vocab)
            truth_table[ei, dim] = 1.0

    def _encode_binary_facts(
        self,
        bin_state: dict[tuple[str, str, str, bool], bool],
        facts: tuple[PWAtom, ...],
        vocab: ProblemVocab,
    ) -> None:
        for atom in facts:
            if atom.obj is None:
                continue
            if atom.relation not in vocab.bin_index:
                continue
            bin_state[(atom.relation, atom.subject, atom.obj, atom.negated)] = True

    def _build_rule_matrices(
        self,
        rules: list[PWRule],
        vocab: ProblemVocab,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_unary = 2 * len(vocab.predicates)
        n_rules = len(rules)
        if n_rules == 0:
            return np.zeros((n_unary, 0)), np.zeros((0, n_unary)), np.zeros(0)

        W_rule = np.zeros((n_unary, n_rules))
        W_cons = np.zeros((n_rules, n_unary))
        thresholds = np.zeros(n_rules)

        for ri, rule in enumerate(rules):
            for ant in rule.antecedents:
                dim = self._unary_dim_offset(ant.relation, ant.negated, vocab)
                W_rule[dim, ri] = 1.0
            thresholds[ri] = len(rule.antecedents) - 0.5
            cons_dim = self._unary_dim_offset(
                rule.consequent.relation, rule.consequent.negated, vocab,
            )
            W_cons[ri, cons_dim] = 1.0

        return W_rule, W_cons, thresholds

    def _compile_ground_rules(
        self,
        rules: list[PWRule],
        vocab: ProblemVocab,
    ) -> list[tuple[PWRule, list[str | None]]]:
        compiled: list[tuple[PWRule, list[str | None]]] = []
        entities = list(vocab.entities)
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
        ground_rules: list[tuple[PWRule, list[str | None]]],
        bin_state: dict[tuple[str, str, str, bool], bool],
        vocab: ProblemVocab,
    ) -> None:
        for rule, bindings in ground_rules:
            for binding in bindings:
                grounded_ants = [self._ground_atom(ant, binding) for ant in rule.antecedents]
                cons = self._ground_atom(rule.consequent, binding)

                all_satisfied = True
                for g_ant in grounded_ants:
                    if not self._check_atom(truth_table, bin_state, g_ant, vocab):
                        all_satisfied = False
                        break

                if all_satisfied:
                    self._set_atom(truth_table, bin_state, cons, vocab)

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
        vocab: ProblemVocab,
    ) -> bool:
        if atom.obj is not None:
            return bin_state.get((atom.relation, atom.subject, atom.obj, atom.negated), False)
        if atom.subject not in vocab.ent_index:
            return False
        if atom.relation not in vocab.pred_index:
            return False
        ei = vocab.ent_index[atom.subject]
        dim = self._unary_dim_offset(atom.relation, atom.negated, vocab)
        return truth_table[ei, dim] > 0.5

    def _set_atom(
        self,
        truth_table: np.ndarray,
        bin_state: dict[tuple[str, str, str, bool], bool],
        atom: PWAtom,
        vocab: ProblemVocab,
    ) -> None:
        if atom.obj is not None:
            bin_state[(atom.relation, atom.subject, atom.obj, atom.negated)] = True
            return
        if atom.subject not in vocab.ent_index:
            return
        if atom.relation not in vocab.pred_index:
            return
        ei = vocab.ent_index[atom.subject]
        dim = self._unary_dim_offset(atom.relation, atom.negated, vocab)
        truth_table[ei, dim] = 1.0

    def _read_answer(
        self,
        truth_table: np.ndarray,
        bin_state: dict[tuple[str, str, str, bool], bool],
        query: PWAtom,
        vocab: ProblemVocab,
    ) -> str:
        if self._check_atom(truth_table, bin_state, query, vocab):
            return "Yes"
        flipped = query.flip()
        if self._check_atom(truth_table, bin_state, flipped, vocab):
            return "No"
        return "Unknown"

    def build_oracle_targets(self, problem: PWProblem) -> dict[str, Any]:
        """Build supervision targets using per-problem vocab, padded to MAX slots."""
        vocab = self.build_vocab(problem)
        n_ent = len(vocab.entities)
        n_pred = len(vocab.predicates)
        n_unary = 2 * n_pred

        # Build raw truth table
        oracle_tt = np.zeros((n_ent, n_unary))
        self._encode_facts(oracle_tt, problem.facts, vocab)

        # Pad to MAX_ENTITY_SLOTS x 2*MAX_PRED_SLOTS
        target_tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
        target_tt[:n_ent, :n_pred] = oracle_tt[:, :n_pred]
        target_tt[:n_ent, MAX_PRED_SLOTS:MAX_PRED_SLOTS + n_pred] = oracle_tt[:, n_pred:]

        tt_mask = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
        tt_mask[:n_ent, :n_pred] = 1.0

        # Known/polarity targets
        known_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
        polarity_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
        known_mask = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)

        for e in range(n_ent):
            for p in range(n_pred):
                known_mask[e, p] = 1.0
                pos_stated = oracle_tt[e, p] > 0.5
                neg_stated = oracle_tt[e, n_pred + p] > 0.5
                if pos_stated or neg_stated:
                    known_target[e, p] = 1.0
                    polarity_target[e, p] = 1.0 if pos_stated else 0.0

        polarity_mask = known_target.copy()

        # Query targets
        q_ent_target = vocab.ent_index.get(problem.query.subject, -1)
        q_pred = problem.query.relation
        q_negated = problem.query.negated
        q_pred_target = vocab.pred_index.get(q_pred, -1)
        if q_pred_target >= 0 and q_negated:
            q_pred_target += MAX_PRED_SLOTS

        # Rule targets (universal unary only)
        universal_rules = [r for r in problem.rules if _is_universal_unary(r)]
        W_rule_oracle, W_cons_oracle, thresh_oracle = self._build_rule_matrices(
            universal_rules, vocab,
        )
        n_rules_actual = len(universal_rules)

        rule_target_pos = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
        rule_target_neg = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
        cons_target_pos = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
        cons_target_neg = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
        threshold_target = np.ones(MAX_RULES, dtype=np.float32)

        if n_rules_actual > 0:
            rule_target_pos[:n_pred, :n_rules_actual] = W_rule_oracle[:n_pred, :]
            rule_target_neg[:n_pred, :n_rules_actual] = W_rule_oracle[n_pred:, :]
            cons_target_pos[:n_rules_actual, :n_pred] = W_cons_oracle[:, :n_pred]
            cons_target_neg[:n_rules_actual, :n_pred] = W_cons_oracle[:, n_pred:]
            threshold_target[:n_rules_actual] = thresh_oracle

        rule_mask = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
        rule_mask[:n_pred, :n_rules_actual] = 1.0
        cons_mask = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
        cons_mask[:n_rules_actual, :n_pred] = 1.0
        threshold_mask = np.zeros(MAX_RULES, dtype=np.float32)
        threshold_mask[:n_rules_actual] = 1.0

        return {
            "_oracle_tt": target_tt,
            "_oracle_tt_mask": tt_mask,
            "_oracle_known_target": known_target,
            "_oracle_polarity_target": polarity_target,
            "_oracle_known_mask": known_mask,
            "_oracle_polarity_mask": polarity_mask,
            "_query_entity_target": q_ent_target,
            "_query_pred_target": q_pred_target,
            "_oracle_rule_target_pos": rule_target_pos,
            "_oracle_rule_target_neg": rule_target_neg,
            "_oracle_cons_target_pos": cons_target_pos,
            "_oracle_cons_target_neg": cons_target_neg,
            "_oracle_threshold_target": threshold_target,
            "_oracle_rule_mask": rule_mask,
            "_oracle_cons_mask": cons_mask,
            "_oracle_threshold_mask": threshold_mask,
        }
