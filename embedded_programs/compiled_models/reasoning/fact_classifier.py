"""
Position-guided fact extraction from GPT-2 hidden states.

At each known entity position, reads the hidden state and predicts which
predicates are true for that entity. At each known predicate position, reads
the hidden state and predicts rule antecedent/consequent weights.

Truth table extraction uses bilinear scoring: for each (entity_i, predicate_j)
pair, projects both hidden states and computes a compatibility score. This
avoids the attention-collapse failure mode where self-attention either degenerates
to uniform or collapses to fixed positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
    SoftBCPInputs,
)

PROJ_DIM = 128
MAX_SEQ_LEN = 256


class FactClassifier(nn.Module):
    """Position-guided fact extraction from GPT-2 hidden states.

    Truth table cells are scored via bilinear interaction between entity and
    predicate hidden states. Query/rule/cons heads use single-position MLPs.

    Same output interface as SlotEncoder (produces SoftBCPInputs) but takes
    entity/predicate positions as input instead of discovering them via
    attention.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        n_entity_slots: int = MAX_ENTITY_SLOTS,
        n_pred_slots: int = MAX_PRED_SLOTS,
        n_rules: int = MAX_RULES,
        proj_dim: int = PROJ_DIM,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_entity_slots = n_entity_slots
        self.n_pred_slots = n_pred_slots
        self.n_rules = n_rules
        self.context_dim = hidden_dim  # for backward compat with probe code
        self.dropout = nn.Dropout(dropout)

        # Bilinear fact scorer: entity_proj(h_ent) @ W_bilinear @ pred_proj(h_pred)^T
        # Each entity-predicate pair gets a scalar score -> sigmoid -> truth value
        self.entity_proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        self.pred_proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        # Learned bilinear weight: (proj_dim, proj_dim)
        self.fact_bilinear = nn.Bilinear(proj_dim, proj_dim, 1, bias=True)
        # Known gate: separate projections to avoid interference with fact scorer.
        # Shared projections caused 33% false positive rate on unknown cells.
        self.entity_proj_known = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        self.pred_proj_known = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        self.known_bilinear = nn.Bilinear(proj_dim, proj_dim, 1, bias=True)

        # Query entity: MLP on [entity_hidden; prediction_position_hidden].
        # Uses concatenation + MLP instead of bilinear because bilinear has a
        # dead gradient zone: when all entity projections are similar, the CE
        # gradients cancel exactly (sum of dL/d_logit_i * d_logit_i/dW = 0).
        # MLP avoids this via the hidden layer nonlinearity breaking the symmetry.
        self.query_entity_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        # Query predicate: bilinear matching between predicate token and prediction position.
        # Outputs 2 logits per predicate (positive and negative polarity).
        self.pred_query_proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        self.question_pred_proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )
        self.query_pred_bilinear = nn.Bilinear(proj_dim, proj_dim, 2, bias=True)

        # Per-predicate: rule antecedent weights (positive and negative)
        self.rule_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_rules),
        )
        self.rule_head_neg = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_rules),
        )

        # Per-predicate: rule consequent weights (positive and negative)
        self.cons_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_rules),
        )
        self.cons_head_neg = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_rules),
        )

        self.threshold_logits = nn.Parameter(torch.zeros(n_rules))

        # Diagnostic probe: set to {} to capture intermediates, None to disable
        self._probe_data: dict | None = None
        # Attention weights placeholder for backward compat with attention_supervision_loss
        self.last_attn_weights: list = []

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.Bilinear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Truth table, rules, and consequents must default to OFF (sparse).
        # sigmoid(-3) ≈ 0.05, so cells are inactive until learned.
        # This prevents the all-1s failure mode where every query returns True.
        with torch.no_grad():
            self.fact_bilinear.bias.fill_(-3.0)
            self.known_bilinear.bias.fill_(-2.0)  # sigmoid(-2)≈0.12; conservative to reduce false positives
            self.rule_head[-1].bias.fill_(-3.0)
            self.rule_head_neg[-1].bias.fill_(-3.0)
            self.cons_head[-1].bias.fill_(-3.0)
            self.cons_head_neg[-1].bias.fill_(-3.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        entity_positions: list[list[int]],
        pred_positions: list[list[int]],
        prediction_positions: torch.Tensor | None = None,
    ) -> SoftBCPInputs:
        B, S, _ = hidden_states.shape
        K = self.n_entity_slots
        P = self.n_pred_slots
        device = hidden_states.device
        dtype = hidden_states.dtype

        # 1. Gather entity hidden states
        entity_hiddens = torch.zeros(B, K, self.hidden_dim, device=device, dtype=dtype)
        entity_mask = torch.zeros(B, K, device=device, dtype=dtype)

        for b in range(B):
            positions_b = entity_positions[b] if b < len(entity_positions) else []
            for i, pos in enumerate(positions_b):
                if i >= K or pos < 0 or pos >= S:
                    continue
                entity_hiddens[b, i] = hidden_states[b, pos]
                entity_mask[b, i] = 1.0

        # 2. Gather predicate hidden states
        pred_hiddens = torch.zeros(B, P, self.hidden_dim, device=device, dtype=dtype)
        pred_mask = torch.zeros(B, P, device=device, dtype=dtype)

        for b in range(B):
            positions_b = pred_positions[b] if b < len(pred_positions) else []
            for i, pos in enumerate(positions_b):
                if i >= P or pos < 0 or pos >= S:
                    continue
                pred_hiddens[b, i] = hidden_states[b, pos]
                pred_mask[b, i] = 1.0

        # 3. Bilinear fact scoring: for each (entity_i, pred_j) pair
        ent_proj = self.entity_proj(entity_hiddens)   # (B, K, proj_dim)
        prd_proj = self.pred_proj(pred_hiddens)        # (B, P, proj_dim)

        # Expand for pairwise: (B, K, P, proj_dim)
        ent_expanded = ent_proj.unsqueeze(2).expand(B, K, P, -1)
        prd_expanded = prd_proj.unsqueeze(1).expand(B, K, P, -1)

        # Bilinear score: (B, K, P, 1) -> (B, K, P)
        fact_logits = self.fact_bilinear(
            ent_expanded.reshape(B * K * P, -1),
            prd_expanded.reshape(B * K * P, -1),
        ).reshape(B, K, P)

        # Known gate: P(fact is stated at all) — uses separate projections
        ent_known_proj = self.entity_proj_known(entity_hiddens)  # (B, K, proj_dim)
        prd_known_proj = self.pred_proj_known(pred_hiddens)       # (B, P, proj_dim)
        ent_known_exp = ent_known_proj.unsqueeze(2).expand(B, K, P, -1)
        prd_known_exp = prd_known_proj.unsqueeze(1).expand(B, K, P, -1)
        known_logits = self.known_bilinear(
            ent_known_exp.reshape(B * K * P, -1),
            prd_known_exp.reshape(B * K * P, -1),
        ).reshape(B, K, P)

        self.last_known_logits = known_logits
        self.last_fact_logits = fact_logits

        if self._probe_data is not None:
            self._probe_data["entity_ctx"] = entity_hiddens.detach().clone()
            self._probe_data["fact_logits"] = fact_logits.detach().clone()
            self._probe_data["known_logits"] = known_logits.detach().clone()

        # 4. Build truth table from known gate + polarity
        # known≈0 → both columns ≈0 → Unknown; known≈1 → polarity decides True/False
        known = torch.sigmoid(known_logits)
        polarity = torch.sigmoid(fact_logits)
        truth_table = torch.zeros(B, K, 2 * P, device=device, dtype=dtype)
        truth_table[:, :, :P] = known * polarity
        truth_table[:, :, P:] = known * (1 - polarity)

        # 5. Query entity: MLP on [entity_hidden; prediction_position_hidden]
        if prediction_positions is not None:
            question_ctx = torch.zeros(B, self.hidden_dim, device=device, dtype=dtype)
            for b in range(B):
                pp = int(prediction_positions[b, 0].item())
                if 0 <= pp < S:
                    question_ctx[b] = hidden_states[b, pp]
        else:
            question_ctx = torch.zeros(B, self.hidden_dim, device=device, dtype=dtype)

        question_ctx_expanded = question_ctx.unsqueeze(1).expand(B, K, -1)
        entity_with_ctx = torch.cat([entity_hiddens, question_ctx_expanded], dim=-1)
        query_entity_logits = self.query_entity_head(entity_with_ctx).squeeze(-1)
        query_entity_logits = query_entity_logits.masked_fill(entity_mask == 0, -1e9)
        query_entity = F.softmax(query_entity_logits, dim=-1)
        self.last_query_entity_logits = query_entity_logits
        self.last_entity_mask = entity_mask

        # 6. Query predicate: bilinear matching predicate tokens vs prediction position
        prd_q_proj = self.pred_query_proj(pred_hiddens)        # (B, P, proj_dim)
        q_pred_proj = self.question_pred_proj(question_ctx)    # (B, proj_dim)
        q_pred_expanded = q_pred_proj.unsqueeze(1).expand(B, P, -1)  # (B, P, proj_dim)
        query_pred_raw = self.query_pred_bilinear(
            prd_q_proj.reshape(B * P, -1),
            q_pred_expanded.reshape(B * P, -1),
        ).reshape(B, P, 2)  # (B, P, 2) — pos and neg logits
        query_pred_pos = query_pred_raw[:, :, 0]
        query_pred_neg = query_pred_raw[:, :, 1]
        query_pred_combined = torch.cat([query_pred_pos, query_pred_neg], dim=-1)
        query_pred_mask = torch.cat([pred_mask, pred_mask], dim=-1)
        query_pred_combined = query_pred_combined.masked_fill(query_pred_mask == 0, -1e9)
        query_pred = F.softmax(query_pred_combined, dim=-1)
        self.last_query_pred_logits = query_pred_combined
        self.last_pred_mask = pred_mask

        # 7. Rules from predicate hidden states
        # Each predicate contributes two antecedent weights per rule: one for
        # "pred is true" (pos) and one for "pred is false" (neg).
        rule_logits_pos = self.rule_head(pred_hiddens)        # (B, P, n_rules)
        rule_logits_neg = self.rule_head_neg(pred_hiddens)    # (B, P, n_rules)
        W_rule = torch.cat([torch.sigmoid(rule_logits_pos),
                            torch.sigmoid(rule_logits_neg)], dim=1)  # (B, 2P, n_rules)

        cons_logits_pos = self.cons_head(pred_hiddens)        # (B, P, n_rules)
        cons_logits_neg = self.cons_head_neg(pred_hiddens)    # (B, P, n_rules)
        W_cons = torch.cat([torch.sigmoid(cons_logits_pos),
                            torch.sigmoid(cons_logits_neg)], dim=1).transpose(1, 2)  # (B, n_rules, 2P)

        # Store raw logits for rule_classification_loss (pre-sigmoid for clean gradients)
        self.last_rule_logits_pos = rule_logits_pos
        self.last_rule_logits_neg = rule_logits_neg
        self.last_cons_logits_pos = cons_logits_pos
        self.last_cons_logits_neg = cons_logits_neg

        # softplus instead of sigmoid: oracle thresholds (len(antecedents) - 0.5) can exceed 1.0
        thresholds = F.softplus(self.threshold_logits).unsqueeze(0).expand(B, -1)

        return SoftBCPInputs(
            truth_table=truth_table,
            W_rule=W_rule,
            W_cons=W_cons,
            thresholds=thresholds,
            query_entity=query_entity,
            query_pred=query_pred,
            slot_attn_weights=None,
        )
