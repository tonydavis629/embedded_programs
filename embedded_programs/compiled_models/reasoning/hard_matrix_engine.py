"""
Hard matrix-format BCP engine for inference on discretized SlotEncoder outputs.

Mirrors CompiledHornClauseEngine.forward_step but operates on discretized torch
tensors. Used as the inference-time engine when SlotEncoder extracts structured
inputs from hidden states -- the soft engine provides gradients during training
while this engine provides exact True/False/Unknown answers.
"""
from __future__ import annotations

import numpy as np


class HardMatrixEngine:
    """
    Discrete fixpoint engine operating on binary truth tables and rule matrices.

    Accepts numpy arrays produced by discretizing SlotEncoder outputs and runs
    the same forward-chaining loop as CompiledHornClauseEngine.forward_step.
    Returns 0=True, 1=False, 2=Unknown.
    """

    def solve(
        self,
        truth_table: np.ndarray,
        W_rule: np.ndarray,
        W_cons: np.ndarray,
        thresholds: np.ndarray,
        query_entity_idx: int,
        query_pred_idx: int,
        n_steps: int = 10,
    ) -> int:
        """
        Run fixpoint propagation and read the query answer.

        Args:
            truth_table: (n_entities, 2*n_preds) binary.
            W_rule: (2*n_preds, n_rules) binary.
            W_cons: (n_rules, 2*n_preds) binary.
            thresholds: (n_rules,) firing thresholds.
            query_entity_idx: entity index for the query.
            query_pred_idx: index into the full 2*n_preds dimension.
                If < n_preds: positive query (True if pos set, False if neg set).
                If >= n_preds: negative query (True if neg set, False if pos set).
            n_steps: maximum propagation steps.

        Returns:
            0 if True, 1 if False, 2 if Unknown.
        """
        n_preds = truth_table.shape[1] // 2
        tt = truth_table.copy().astype(np.float64)

        for _ in range(n_steps):
            prev = tt.copy()
            activations = tt @ W_rule
            fired = (activations >= thresholds).astype(np.float64)
            new_facts = fired @ W_cons
            tt = np.where((tt + (new_facts > 0.5).astype(np.float64)) > 0.5, 1.0, 0.0)
            if np.allclose(tt, prev, atol=1e-6):
                break

        if query_pred_idx < n_preds:
            # Positive query: check positive column for True, negative for False
            true_idx = query_pred_idx
            false_idx = query_pred_idx + n_preds
        else:
            # Negative query: check negative column for True, positive for False
            true_idx = query_pred_idx
            false_idx = query_pred_idx - n_preds

        if tt[query_entity_idx, true_idx] > 0.5:
            return 0  # True
        if tt[query_entity_idx, false_idx] > 0.5:
            return 1  # False
        return 2  # Unknown
