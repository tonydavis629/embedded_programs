"""
GPT-2 operation classifier for word arithmetic problems.

Uses a 2-layer transformer with FFN blocks over projected GPT-2 token embeddings,
then attention-weighted pooling via a learned query, to classify the arithmetic
operation (ADD/SUB/MUL/DIV) from natural language context.

Supports both single-op (backward compat) and multi-op per-slot prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT,
    NUM_OP_TYPES,
)
from embedded_programs.data.arithmetic import MAX_OPS


class GPT2OperationClassifier(nn.Module):
    """Classifies arithmetic operation from non-digit context tokens.

    Architecture:
        proj(hidden) + pos_embed → 2x (self_attn + residual + LayerNorm + FFN + residual + LayerNorm)
        → attention pooling via learned query → classifier
    """

    def __init__(self, hidden_dim: int, internal_dim: int = 384, num_heads: int = 4,
                 num_layers: int = 2, ffn_dim: int = 768, max_seq_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(hidden_dim, internal_dim), nn.ReLU())
        self.pos_embed = nn.Embedding(max_seq_len, internal_dim)
        self.dropout = nn.Dropout(dropout)

        # Multi-layer transformer stack
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'self_attn': nn.MultiheadAttention(internal_dim, num_heads, batch_first=True, dropout=dropout),
                'norm1': nn.LayerNorm(internal_dim),
                'ffn': nn.Sequential(
                    nn.Linear(internal_dim, ffn_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(ffn_dim, internal_dim),
                ),
                'norm2': nn.LayerNorm(internal_dim),
            }))

        # Attention pooling: learned query attends over contextualized tokens
        self.pool_query = nn.Parameter(torch.randn(1, 1, internal_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(internal_dim, num_heads=1, batch_first=True)

        # Single-op head (backward compat)
        self.classifier = nn.Linear(internal_dim, NUM_OP_TYPES)  # 4 classes

        # Multi-op: per-slot learned queries → per-slot pooled vectors → per-slot classifiers
        self.slot_queries = nn.Parameter(torch.randn(1, MAX_OPS, internal_dim) * 0.02)
        self.slot_pool_attn = nn.MultiheadAttention(internal_dim, num_heads=4, batch_first=True)
        self.slot_classifier = nn.Linear(internal_dim, NUM_OP_TYPES)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor,
                multi_op: bool = False) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, hidden_dim)
            mask: (B, T) bool — True for non-digit tokens to pool over
            multi_op: if True, return (B, MAX_OPS, NUM_OP_TYPES) per-slot logits
        Returns:
            logits: (B, NUM_OP_TYPES) if not multi_op, else (B, MAX_OPS, NUM_OP_TYPES)
        """
        B, T, _ = hidden_states.shape

        # Project and add positional embeddings
        x = self.proj(hidden_states)  # (B, T, internal_dim)
        positions = torch.arange(T, device=hidden_states.device)
        x = x + self.pos_embed(positions).unsqueeze(0)  # broadcast over B

        key_padding_mask = ~mask  # (B, T) — True = ignore

        for layer in self.layers:
            attn_out, _ = layer['self_attn'](x, x, x, key_padding_mask=key_padding_mask)
            x = layer['norm1'](x + self.dropout(attn_out))
            x = layer['norm2'](x + self.dropout(layer['ffn'](x)))

        # Attention pooling: learned query attends over contextualized tokens
        query = self.pool_query.expand(B, -1, -1)  # (B, 1, internal_dim)
        pooled, _ = self.pool_attn(
            query, x, x, key_padding_mask=key_padding_mask
        )  # (B, 1, internal_dim)

        pooled_vec = self.dropout(pooled.squeeze(1))  # (B, internal_dim)

        if multi_op:
            # Per-slot attention pooling: each slot query attends independently
            slot_q = self.slot_queries.expand(B, -1, -1)  # (B, MAX_OPS, D)
            slot_pooled, _ = self.slot_pool_attn(
                slot_q, x, x, key_padding_mask=key_padding_mask
            )  # (B, MAX_OPS, D)
            slot_pooled = self.dropout(slot_pooled)
            return self.slot_classifier(slot_pooled)  # (B, MAX_OPS, NUM_OP_TYPES)
        return self.classifier(pooled_vec)  # (B, 4)


def gpt2_operation_classification_loss(
    classifier: GPT2OperationClassifier,
    hidden_states: torch.Tensor,
    role_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute operation classification loss on word problem samples.

    Supports both single-op (synth_op) and multi-op (synth_ops) targets.
    Multi-op targets are (B, MAX_OPS) with -1 padding; single-op targets are (B,).

    Args:
        classifier: GPT2OperationClassifier module
        hidden_states: (B, T, hidden_dim) from classifier layer
        role_logits: (B, T, NUM_ROLES) from ExpressionDetector (early layer)
        batch: batch dict with synth_op/synth_ops and attention_mask
    """
    device = hidden_states.device

    wp_ops = batch.get("synth_ops")  # (B, MAX_OPS) or None
    wp_op = batch.get("synth_op")    # (B,) or None

    attn_mask = batch["attention_mask"].bool()
    pred_roles = role_logits.argmax(-1)
    non_digit_mask = (pred_roles != ROLE_DIGIT) & attn_mask

    losses = []

    # Split single-op and multi-op samples to route through correct heads.
    # Single-op (synth_op >= 0) → single-op classifier head
    # Multi-op (2+ valid slots in synth_ops) → per-slot multi-op head
    if wp_op is not None:
        single_valid = wp_op >= 0
        if single_valid.any():
            logits = classifier(
                hidden_states[single_valid], non_digit_mask[single_valid],
            )
            losses.append(F.cross_entropy(logits, wp_op[single_valid]))

    if wp_ops is not None:
        # Multi-op: samples with 2+ valid op slots
        n_valid_slots = (wp_ops >= 0).sum(dim=-1)  # (B,)
        is_multi = n_valid_slots >= 2
        if is_multi.any():
            multi_hidden = hidden_states[is_multi]
            multi_mask = non_digit_mask[is_multi]
            multi_targets = wp_ops[is_multi]  # (N, MAX_OPS)

            logits = classifier(multi_hidden, multi_mask, multi_op=True)

            logits_flat = logits.view(-1, NUM_OP_TYPES)
            targets_flat = multi_targets.view(-1)
            slot_valid = targets_flat >= 0
            if slot_valid.any():
                losses.append(F.cross_entropy(logits_flat[slot_valid], targets_flat[slot_valid]))

    if not losses:
        return torch.tensor(0.0, device=device)
    return sum(losses) / len(losses)
