"""
Operation classifier for Llama word arithmetic problems.

Uses a 2-layer transformer with FFN blocks over projected token embeddings,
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


class LlamaOperationClassifier(nn.Module):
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
        # Multi-op head: predicts one op per operator slot
        self.multi_op_head = nn.Linear(internal_dim, MAX_OPS * NUM_OP_TYPES)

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
            return self.multi_op_head(pooled_vec).view(B, MAX_OPS, NUM_OP_TYPES)
        return self.classifier(pooled_vec)  # (B, 4)


def llama_operation_classification_loss(
    classifier: LlamaOperationClassifier,
    hidden_states: torch.Tensor,
    role_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute operation classification loss on word problem samples.

    Supports both single-op (synth_op) and multi-op (synth_ops) targets.
    Multi-op targets are (B, MAX_OPS) with -1 padding; single-op targets are (B,).
    """
    device = hidden_states.device

    # Check for multi-op targets first
    wp_ops = batch.get("synth_ops")  # (B, MAX_OPS) or None
    wp_op = batch.get("synth_op")    # (B,) or None

    if wp_ops is not None:
        # Multi-op path: any sample with at least one valid op slot
        has_valid = (wp_ops >= 0).any(dim=-1)  # (B,)
        if not has_valid.any():
            return torch.tensor(0.0, device=device)

        attn_mask = batch["attention_mask"].bool()
        pred_roles = role_logits.argmax(-1)
        non_digit_mask = (pred_roles != ROLE_DIGIT) & attn_mask

        valid_hidden = hidden_states[has_valid]
        valid_mask = non_digit_mask[has_valid]
        valid_targets = wp_ops[has_valid]  # (N, MAX_OPS)

        logits = classifier(valid_hidden, valid_mask, multi_op=True)  # (N, MAX_OPS, NUM_OP_TYPES)

        # Flatten and mask out -1 padding
        logits_flat = logits.view(-1, NUM_OP_TYPES)
        targets_flat = valid_targets.view(-1)
        slot_valid = targets_flat >= 0
        if not slot_valid.any():
            return torch.tensor(0.0, device=device)
        return F.cross_entropy(logits_flat[slot_valid], targets_flat[slot_valid])

    # Single-op fallback path
    if wp_op is None:
        return torch.tensor(0.0, device=device)

    valid = wp_op >= 0
    if not valid.any():
        return torch.tensor(0.0, device=device)

    attn_mask = batch["attention_mask"].bool()
    pred_roles = role_logits.argmax(-1)
    non_digit_mask = (pred_roles != ROLE_DIGIT) & attn_mask

    valid_hidden = hidden_states[valid]
    valid_mask = non_digit_mask[valid]
    valid_targets = wp_op[valid]

    logits = classifier(valid_hidden, valid_mask)
    return F.cross_entropy(logits, valid_targets)
