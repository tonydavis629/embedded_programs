"""
Slot attention encoder that extracts structured reasoning inputs from transformer
hidden states.

Rather than using explicit entity and predicate classifiers, SlotEncoder maintains
learned slot embeddings for entity and predicate slots and refines them over several
rounds of attention against the encoder hidden states via a GRU update. The refined
entity and predicate slot representations are then used to construct the full
SoftBCPInputs bundle: a bilinear fact table, rule/consequent weight matrices derived
from predicate slot projections, and query entity/predicate distributions.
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

SLOT_DIM = 128
SLOT_ITERS = 3


class SlotEncoder(nn.Module):
    """
    Maps transformer hidden states to a SoftBCPInputs bundle.

    Iteratively refines learned entity and predicate slot embeddings against the
    encoder output using scaled dot-product attention and a GRU cell. The final slots
    are used to build a bilinear entity-predicate fact table, rule/consequent weight
    matrices (via rule_head and cons_head projections over predicate slots), learnable
    rule firing thresholds, and soft query entity/predicate distributions.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        slot_dim: int = SLOT_DIM,
        n_entity_slots: int = MAX_ENTITY_SLOTS,
        n_pred_slots: int = MAX_PRED_SLOTS,
        n_rules: int = MAX_RULES,
        n_slot_iters: int = SLOT_ITERS,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.n_entity_slots = n_entity_slots
        self.n_pred_slots = n_pred_slots
        self.n_rules = n_rules
        self.n_slot_iters = n_slot_iters

        self.entity_slots = nn.Parameter(torch.randn(n_entity_slots, slot_dim) * 0.02)
        self.pred_slots = nn.Parameter(torch.randn(n_pred_slots, slot_dim) * 0.02)

        self.h_to_key = nn.Linear(hidden_dim, slot_dim, bias=False)
        self.h_to_value = nn.Linear(hidden_dim, slot_dim, bias=False)
        self.slot_to_query = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_gru = nn.GRUCell(slot_dim, slot_dim)

        self.fact_bilinear = nn.Bilinear(slot_dim, slot_dim, 1)
        self.fact_dropout = nn.Dropout(0.1)

        self.rule_head = nn.Linear(slot_dim, n_rules)
        self.cons_head = nn.Linear(slot_dim, n_rules)
        self.threshold_logits = nn.Parameter(torch.zeros(n_rules))
        self.query_entity_head = nn.Linear(slot_dim, 1)
        self.query_pred_head = nn.Linear(slot_dim, 2)

        self._init_weights()

    def _init_weights(self):
        for mod in (self.h_to_key, self.h_to_value, self.slot_to_query):
            nn.init.xavier_uniform_(mod.weight)
        nn.init.xavier_uniform_(self.fact_bilinear.weight)
        nn.init.zeros_(self.fact_bilinear.bias)
        nn.init.normal_(self.rule_head.weight, std=0.02)
        nn.init.zeros_(self.rule_head.bias)
        nn.init.normal_(self.cons_head.weight, std=0.02)
        nn.init.zeros_(self.cons_head.bias)
        nn.init.normal_(self.query_entity_head.weight, std=0.02)
        nn.init.zeros_(self.query_entity_head.bias)
        nn.init.normal_(self.query_pred_head.weight, std=0.02)
        nn.init.zeros_(self.query_pred_head.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SoftBCPInputs:
        B, S, _ = hidden_states.shape
        keys = self.h_to_key(hidden_states)
        values = self.h_to_value(hidden_states)

        mask = attention_mask.unsqueeze(1).float()

        entity_reps = self.entity_slots.unsqueeze(0).expand(B, -1, -1)
        pred_reps = self.pred_slots.unsqueeze(0).expand(B, -1, -1)

        all_slots = torch.cat([entity_reps, pred_reps], dim=1)
        all_attn_weights = None

        for _ in range(self.n_slot_iters):
            queries = self.slot_to_query(all_slots)
            attn_logits = torch.bmm(queries, keys.transpose(1, 2)) / (self.slot_dim ** 0.5)
            attn_logits = attn_logits.masked_fill(mask == 0, float("-inf"))
            attn_weights = F.softmax(attn_logits, dim=-1)
            all_attn_weights = attn_weights
            updates = torch.bmm(attn_weights, values)
            flat_slots = all_slots.reshape(B * (self.n_entity_slots + self.n_pred_slots), self.slot_dim)
            flat_updates = updates.reshape(B * (self.n_entity_slots + self.n_pred_slots), self.slot_dim)
            flat_out = self.slot_gru(flat_updates, flat_slots)
            all_slots = flat_out.reshape(B, self.n_entity_slots + self.n_pred_slots, self.slot_dim)

        entity_reps = all_slots[:, :self.n_entity_slots]
        pred_reps = all_slots[:, self.n_entity_slots:]

        K = self.n_entity_slots
        M = self.n_pred_slots
        ent_expanded = entity_reps.unsqueeze(2).expand(B, K, M, self.slot_dim)
        pred_expanded = pred_reps.unsqueeze(1).expand(B, K, M, self.slot_dim)
        fact_logits = self.fact_bilinear(
            ent_expanded.reshape(B * K * M, self.slot_dim),
            pred_expanded.reshape(B * K * M, self.slot_dim),
        ).reshape(B, K, M)

        fact_logits = self.fact_dropout(fact_logits)
        pos_facts = torch.sigmoid(fact_logits)
        neg_facts = torch.sigmoid(-fact_logits)
        truth_table = torch.cat([pos_facts, neg_facts], dim=-1)

        rule_logits = self.rule_head(pred_reps)
        W_rule_pos = torch.sigmoid(rule_logits).transpose(1, 2)
        W_rule_neg = torch.sigmoid(-rule_logits).transpose(1, 2)
        W_rule = torch.cat([W_rule_pos, W_rule_neg], dim=-1).transpose(1, 2)

        cons_logits = self.cons_head(pred_reps)
        W_cons_pos = F.softmax(cons_logits, dim=1)
        W_cons_neg = F.softmax(-cons_logits, dim=1)
        W_cons = torch.cat([W_cons_pos, W_cons_neg], dim=1).transpose(1, 2)

        thresholds = torch.sigmoid(self.threshold_logits).unsqueeze(0).expand(B, -1)

        query_entity = F.softmax(self.query_entity_head(entity_reps).squeeze(-1), dim=-1)
        query_pred_raw = self.query_pred_head(pred_reps)
        query_pred_pos = query_pred_raw[:, :, 0]
        query_pred_neg = query_pred_raw[:, :, 1]
        query_pred = F.softmax(
            torch.cat([query_pred_pos, query_pred_neg], dim=-1), dim=-1
        )

        return SoftBCPInputs(
            truth_table=truth_table,
            W_rule=W_rule,
            W_cons=W_cons,
            thresholds=thresholds,
            query_entity=query_entity,
            query_pred=query_pred,
            slot_attn_weights=all_attn_weights,
        )
