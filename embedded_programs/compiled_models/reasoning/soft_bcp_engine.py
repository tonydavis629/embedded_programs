"""
Differentiable relaxation of Boolean constraint propagation for end-to-end training.

Replaces hard threshold comparisons with sigmoid gates so that rule firing is a
smooth function of the truth table and weight matrices. Multiple forward steps
accumulate evidence via a soft-max operation. The final readout concatenates the
query-entity-weighted truth table after propagation, the query predicate distribution,
the delta between post- and pre-propagation states (a signal for Unknown detection),
the initial query-weighted truth table, and four scalar "absence" features, then
passes the result through two specialized binary heads (Known vs Unknown, and
True vs False given Known) to produce three-way answer logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


MAX_ENTITY_SLOTS = 16
MAX_PRED_SLOTS = 32
MAX_RULES = 48
N_FORWARD_STEPS = 10

READOUT_DIM = 8 * MAX_PRED_SLOTS + 6  # 262


@dataclass
class SoftBCPInputs:
    """
    Packed inputs for one forward pass of SoftBCPEngine.

    Attributes:
        truth_table: (B, n_entities, 2*n_pred_slots) initial soft truth values,
            with positive predicates in the first half and negations in the second.
        W_rule: (B, 2*n_pred_slots, n_rules) antecedent weight matrix.
        W_cons: (B, n_rules, 2*n_pred_slots) consequent weight matrix.
        thresholds: (B, n_rules) firing threshold per rule.
        query_entity: (B, n_entities) soft attention distribution over entity slots.
        query_pred: (B, 2*n_pred_slots) soft attention distribution over predicate
            slots (positive and negative halves concatenated).
        slot_attn_weights: optional (B, n_slots, seq_len) attention weights from the
            SlotEncoder, retained for visualisation and auxiliary losses.
    """

    truth_table: torch.Tensor
    W_rule: torch.Tensor
    W_cons: torch.Tensor
    thresholds: torch.Tensor
    query_entity: torch.Tensor
    query_pred: torch.Tensor
    slot_attn_weights: torch.Tensor | None = None


@dataclass
class SoftBCPOutput:
    """
    Output from SoftBCPEngine forward pass.

    Attributes:
        known_logits: (B, 2) logits for Known vs Unknown classification.
        polarity_logits: (B, 2) logits for True vs False classification (given Known).
        answer_logits: (B, 3) combined log-probability logits [True, False, Unknown]
            for backward compatibility with existing eval code.
    """

    known_logits: torch.Tensor
    polarity_logits: torch.Tensor
    answer_logits: torch.Tensor


class SoftBCPEngine(nn.Module):
    """
    Trainable differentiable BCP module.

    Runs n_steps of sigmoid-gated forward chaining, then extracts a readout vector
    from the final truth table conditioned on the query entity and predicate
    distributions, and maps it to three-way answer logits via two specialized binary
    heads (Known/Unknown and True/False).
    """

    def __init__(self, n_steps: int = N_FORWARD_STEPS, n_pred_slots: int = MAX_PRED_SLOTS):
        super().__init__()
        self.n_steps = n_steps
        readout_dim = 8 * n_pred_slots + 6
        self.n_pred_slots = n_pred_slots
        self.known_head = nn.Sequential(
            nn.Linear(readout_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )
        self.polarity_head = nn.Sequential(
            nn.Linear(readout_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )

    def soft_forward_step(
        self,
        truth_table: torch.Tensor,
        W_rule: torch.Tensor,
        W_cons: torch.Tensor,
        thresholds: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        W_rule_norm = W_rule / (W_rule.sum(dim=1, keepdim=True) + 1e-8)
        activations = truth_table @ W_rule_norm
        fired = torch.sigmoid(beta * (activations - thresholds.unsqueeze(1)))
        W_cons_norm = W_cons / (W_cons.sum(dim=1, keepdim=True) + 1e-8)
        new_facts = fired @ W_cons_norm
        new_tt = torch.sigmoid(beta * (new_facts - 0.5))
        # Smooth max: a + softplus(b - a, sharp) ≈ max(a, b) with gradient to both
        # High fixed sharpness keeps overshoot small (ln2/20 ≈ 0.035 per step)
        truth_table = truth_table + F.softplus(new_tt - truth_table, beta=20.0)
        truth_table = truth_table.clamp(0.0, 1.0)
        return truth_table

    def forward(
        self,
        inputs: SoftBCPInputs,
        beta: float = 10.0,
    ) -> SoftBCPOutput:
        """
        Run soft BCP and return SoftBCPOutput with two-headed classification.

        Executes n_steps of soft forward chaining, then constructs a readout by
        contracting the final truth table against query_entity to obtain per-predicate
        scores. The readout includes dense vectors (post-propagation, query_pred, delta,
        pre-propagation) plus four scalar "absence" features (delta_norm, max_activation,
        init_max, convergence_gap) that directly encode whether propagation occurred.
        Two binary heads classify Known/Unknown and True/False independently.
        """
        truth_table_init = inputs.truth_table
        truth_table = truth_table_init
        W_rule = inputs.W_rule
        W_cons = inputs.W_cons
        thresholds = inputs.thresholds
        query_entity = inputs.query_entity
        query_pred = inputs.query_pred

        for _ in range(self.n_steps):
            truth_table = self.soft_forward_step(truth_table, W_rule, W_cons, thresholds, beta)

        query_weighted_tt = torch.einsum("bk,bkp->bp", query_entity, truth_table)
        query_weighted_tt_init = torch.einsum("bk,bkp->bp", query_entity, truth_table_init)
        delta = query_weighted_tt - query_weighted_tt_init

        # Scalar "absence" features — direct low-noise signals for "nothing happened"
        delta_norm = delta.norm(dim=-1, keepdim=True)                                          # (B, 1)
        max_activation = query_weighted_tt.max(dim=-1, keepdim=True).values                    # (B, 1)
        init_max = query_weighted_tt_init.max(dim=-1, keepdim=True).values                     # (B, 1)
        n_cells = truth_table.shape[1] * truth_table.shape[2]
        convergence_gap = (truth_table - truth_table_init).abs().sum(dim=(1, 2)).unsqueeze(-1) / n_cells  # (B, 1)

        # Query cell features: pre-computed bilinear interaction between
        # query_weighted_tt and query_pred. The MLP struggles to learn this
        # interaction from concatenated features, so we provide it directly.
        P = self.n_pred_slots
        query_cell_pos = (query_weighted_tt[:, :P] * query_pred[:, :P]).sum(dim=-1, keepdim=True)  # (B, 1)
        query_cell_neg = (query_weighted_tt[:, P:] * query_pred[:, P:]).sum(dim=-1, keepdim=True)  # (B, 1)

        readout = torch.cat([
            query_weighted_tt, query_pred, delta, query_weighted_tt_init,  # (B, 256) existing
            delta_norm, max_activation, init_max, convergence_gap,          # (B, 4) scalars
            query_cell_pos, query_cell_neg,                                  # (B, 2) query cell
        ], dim=-1)

        known_logits = self.known_head(readout)      # (B, 2): [Known, Unknown]
        polarity_logits = self.polarity_head(readout)  # (B, 2): [True, False]

        # Combine into 3-way log-probabilities for backward compatibility
        known_log_probs = F.log_softmax(known_logits, dim=-1)      # (B, 2): [Known, Unknown]
        polarity_log_probs = F.log_softmax(polarity_logits, dim=-1)  # (B, 2): [True, False]
        answer_logits = torch.cat([
            known_log_probs[:, 0:1] + polarity_log_probs[:, 0:1],  # log P(Known)*P(True|Known)
            known_log_probs[:, 0:1] + polarity_log_probs[:, 1:2],  # log P(Known)*P(False|Known)
            known_log_probs[:, 1:2],                                 # log P(Unknown)
        ], dim=-1)

        return SoftBCPOutput(
            known_logits=known_logits,
            polarity_logits=polarity_logits,
            answer_logits=answer_logits,
        )
