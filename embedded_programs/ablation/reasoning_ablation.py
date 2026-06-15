"""
Ablation subclass for reasoning: replaces SoftBCPEngine forward-chaining and
HardMatrixEngine.solve() with TrainableReasoningSolver.
"""
from typing import Any

import numpy as np
import torch

from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
)
from embedded_programs.ablation.trainable_solver import TrainableReasoningSolver


class AblationHornClauseProgram(FrozenHornClauseProgram):
    """FrozenHornClauseProgram with analytical engines replaced by trainable solver."""

    def __init__(self, hidden_dim: int = 768):
        super().__init__(hidden_dim=hidden_dim)
        self.trainable_solver = TrainableReasoningSolver()

    def infer(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        """Run trainable solver on previously extracted bcp_inputs (late layer)."""
        if self.last_bcp_inputs is None:
            return hidden_states

        parsed = self._get_active_inputs(context)
        if parsed is None:
            return hidden_states

        active = parsed[0]
        bcp_inputs = self.last_bcp_inputs

        # Soft path: use trainable solver instead of SoftBCPEngine
        output = self.trainable_solver.soft_forward(bcp_inputs, beta=self.beta)
        self.last_soft_logits = output.answer_logits
        self.last_soft_output = output

        # Hard path: use trainable solver instead of HardMatrixEngine
        hard_tt = (bcp_inputs.truth_table.detach() > 0.5).float().cpu().numpy()
        q_ent = bcp_inputs.query_entity.detach().argmax(dim=-1).cpu().tolist()
        q_pred = bcp_inputs.query_pred.detach().argmax(dim=-1).cpu().tolist()

        if self.enable_hard_rules:
            hard_W_rule = (bcp_inputs.W_rule.detach() > 0.5).float().cpu().numpy()
            hard_W_cons = (bcp_inputs.W_cons.detach() > 0.5).float().cpu().numpy()
            hard_thresholds = bcp_inputs.thresholds.detach().cpu().numpy()
            n_steps = 10
        else:
            n_preds = hard_tt.shape[2] // 2
            hard_W_rule = np.zeros((hard_tt.shape[0], 2 * n_preds, 1))
            hard_W_cons = np.zeros((hard_tt.shape[0], 1, 2 * n_preds))
            hard_thresholds = np.ones((hard_tt.shape[0], 1))
            n_steps = 0

        for local_idx, batch_idx in enumerate(active.tolist()):
            answer = self.trainable_solver.hard_solve(
                hard_tt[local_idx], hard_W_rule[local_idx], hard_W_cons[local_idx],
                hard_thresholds[local_idx], q_ent[local_idx], q_pred[local_idx],
                n_steps=n_steps,
            )
            pred_pos = int(context["prediction_positions"][batch_idx, 0].item())
            self.last_answers[batch_idx] = (answer, pred_pos)

        return hidden_states
