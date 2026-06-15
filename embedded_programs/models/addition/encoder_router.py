"""
Encoder Router: predicts token roles, place-values, and equation types from hidden states.

Replaces ground-truth position metadata at inference time. During training, the router
is supervised against labels derived from batch metadata; at inference, its predictions
are used directly to construct program contexts.

Three output heads share a feature extractor:
  - role_head: per-token classification into 8 roles (NONE, OPERAND_A, OPERAND_B, KIN_GROUP_0..4)
  - place_head: per-token place-value prediction (0=ones .. 9=billions)
  - eq_head: per-sequence equation type (5 kinematics types + "not kinematics")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.data.kinematics import (
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
)

# Role IDs
ROLE_NONE = 0
ROLE_OPERAND_A = 1
ROLE_OPERAND_B = 2
ROLE_KIN_GROUP_0 = 3  # v0
ROLE_KIN_GROUP_1 = 4  # a / a1
ROLE_KIN_GROUP_2 = 5  # t / t1
ROLE_KIN_GROUP_3 = 6  # a2 / t2
ROLE_KIN_GROUP_4 = 7  # t2

NUM_ROLES = 8
NUM_PLACE_VALUES = 10
NUM_EQ_TYPES = 6  # 5 kinematics types + "not kinematics"

EQ_TYPE_NOT_KIN = 5


def masked_mean(features: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """Mean-pool features over the sequence dimension, respecting attention_mask."""
    if attention_mask is None:
        return features.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
    return (features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class EncoderRouter(nn.Module):
    """Predicts token roles, place-values, and equation types from transformer hidden states.

    ~105K parameters. Shared feature extraction with three lightweight heads.
    """

    def __init__(self, hidden_dim: int = 768):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU())
        self.role_head = nn.Linear(128, NUM_ROLES)
        self.place_head = nn.Linear(128, NUM_PLACE_VALUES)
        self.eq_head = nn.Sequential(
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, NUM_EQ_TYPES)
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.shared(hidden_states)          # (B, T, 128)
        role_logits = self.role_head(features)          # (B, T, NUM_ROLES)
        place_logits = self.place_head(features)        # (B, T, NUM_PLACE_VALUES)
        pooled = masked_mean(features, attention_mask)  # (B, 128)
        eq_logits = self.eq_head(pooled)                # (B, NUM_EQ_TYPES)
        return role_logits, place_logits, eq_logits


# ---------------------------------------------------------------------------
# Supervision loss (training)
# ---------------------------------------------------------------------------

def encoder_router_loss(
    role_logits: torch.Tensor,
    place_logits: torch.Tensor,
    eq_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute supervised loss for the encoder router from ground-truth metadata.

    Three cross-entropy terms:
      - role_loss: all tokens, targets built from operand_a/b_positions + input_positions
      - place_loss: only at non-NONE tokens, derived from digit index + number width
      - eq_loss: per-sequence, from batch["equation_type"] (default 5 = not kinematics)
    """
    device = role_logits.device
    B, T, _ = role_logits.shape

    # --- Role targets ---
    role_targets = torch.zeros(B, T, dtype=torch.long, device=device)

    # Spirit20 operands
    op_a = batch.get("operand_a_positions")
    op_b = batch.get("operand_b_positions")
    if op_a is not None:
        for bi in range(B):
            for j in range(op_a.size(1)):
                p = int(op_a[bi, j].item())
                if 0 <= p < T:
                    role_targets[bi, p] = ROLE_OPERAND_A
    if op_b is not None:
        for bi in range(B):
            for j in range(op_b.size(1)):
                p = int(op_b[bi, j].item())
                if 0 <= p < T:
                    role_targets[bi, p] = ROLE_OPERAND_B

    # Kinematics input groups
    inp_pos = batch.get("input_positions")
    if inp_pos is not None:
        for bi in range(B):
            for gi in range(MAX_INPUT_GROUPS):
                role_id = ROLE_KIN_GROUP_0 + gi
                if role_id >= NUM_ROLES:
                    break
                start = gi * MAX_DIGITS_PER_GROUP
                for j in range(MAX_DIGITS_PER_GROUP):
                    idx = start + j
                    if idx < inp_pos.size(1):
                        p = int(inp_pos[bi, idx].item())
                        if 0 <= p < T:
                            role_targets[bi, p] = role_id

    role_loss = F.cross_entropy(
        role_logits.view(B * T, -1), role_targets.view(B * T)
    )

    # --- Place-value targets ---
    non_none_mask = role_targets != ROLE_NONE  # (B, T)
    if non_none_mask.any():
        place_targets = torch.zeros(B, T, dtype=torch.long, device=device)

        # Spirit20: significance = width - 1 - digit_index
        if op_a is not None:
            width_t = batch.get("width")
            if width_t is not None:
                for bi in range(B):
                    w = int(width_t[bi].item())
                    for j in range(op_a.size(1)):
                        p = int(op_a[bi, j].item())
                        if 0 <= p < T and j < w:
                            significance = w - 1 - j
                            place_targets[bi, p] = min(significance, NUM_PLACE_VALUES - 1)
        if op_b is not None:
            width_t = batch.get("width")
            if width_t is not None:
                for bi in range(B):
                    w = int(width_t[bi].item())
                    for j in range(op_b.size(1)):
                        p = int(op_b[bi, j].item())
                        if 0 <= p < T and j < w:
                            significance = w - 1 - j
                            place_targets[bi, p] = min(significance, NUM_PLACE_VALUES - 1)

        # Kinematics: derive significance from abacus position
        # abacus_pos = significance + 1 (beta=1), so significance = abacus_pos - 1
        inp_ab = batch.get("input_abacus")
        if inp_pos is not None and inp_ab is not None:
            for bi in range(B):
                for idx in range(inp_pos.size(1)):
                    p = int(inp_pos[bi, idx].item())
                    if 0 <= p < T:
                        ab = int(inp_ab[bi, idx].item())
                        significance = max(0, ab - 1)
                        place_targets[bi, p] = min(significance, NUM_PLACE_VALUES - 1)

        place_loss = F.cross_entropy(
            place_logits[non_none_mask], place_targets[non_none_mask]
        )
    else:
        place_loss = torch.tensor(0.0, device=device)

    # --- Equation type targets ---
    eq_type_raw = batch.get("equation_type")
    if eq_type_raw is not None:
        eq_targets = eq_type_raw.clone()
        # Map -1 (no kinematics) to EQ_TYPE_NOT_KIN
        eq_targets[eq_targets < 0] = EQ_TYPE_NOT_KIN
        eq_targets = eq_targets.clamp(0, NUM_EQ_TYPES - 1)
        eq_loss = F.cross_entropy(eq_logits, eq_targets.to(device))
    else:
        eq_loss = torch.tensor(0.0, device=device)

    return role_loss + place_loss + 0.5 * eq_loss


# ---------------------------------------------------------------------------
# Extraction functions (inference)
# ---------------------------------------------------------------------------

def extract_spirit20_context(
    role_logits: torch.Tensor,
    place_logits: torch.Tensor,
    seq_len: int,
    operand_width: int = 10,
) -> dict[str, torch.Tensor]:
    """Extract Spirit20 operand positions and abacus values from router predictions.

    Args:
        role_logits: (T, NUM_ROLES) logits for a single sequence
        place_logits: (T, NUM_PLACE_VALUES) logits for a single sequence
        seq_len: sequence length
        operand_width: padded width for operand arrays (default 10)

    Returns:
        Dict with operand_a_positions, operand_a_abacus, operand_b_positions,
        operand_b_abacus tensors of shape (operand_width,).
    """
    device = role_logits.device
    roles = role_logits.argmax(-1)    # (T,)
    places = place_logits.argmax(-1)  # (T,)

    result = {}
    for role_id, prefix in [(ROLE_OPERAND_A, "operand_a"), (ROLE_OPERAND_B, "operand_b")]:
        mask = roles == role_id
        positions = torch.where(mask)[0]
        if len(positions) > 0:
            significances = places[positions]
            # Sort by significance descending (MSB first in text)
            order = significances.argsort(descending=True)
            positions = positions[order]
            significances = significances[order]
            # Convert significance to abacus: abacus_pos = significance + 1
            abacus = significances + 1
        else:
            positions = torch.tensor([], dtype=torch.long, device=device)
            abacus = torch.tensor([], dtype=torch.long, device=device)

        # Pad to operand_width
        n = len(positions)
        pos_padded = torch.full((operand_width,), -1, dtype=torch.long, device=device)
        ab_padded = torch.zeros(operand_width, dtype=torch.long, device=device)
        pos_padded[:min(n, operand_width)] = positions[:operand_width]
        ab_padded[:min(n, operand_width)] = abacus[:operand_width]
        result[f"{prefix}_positions"] = pos_padded
        result[f"{prefix}_abacus"] = ab_padded

    return result


def extract_kinematics_context(
    role_logits: torch.Tensor,
    place_logits: torch.Tensor,
    eq_logits: torch.Tensor,
    input_pos_size: int,
) -> dict[str, torch.Tensor]:
    """Extract kinematics input positions, abacus, and equation type from router predictions.

    Args:
        role_logits: (T, NUM_ROLES) logits for a single sequence
        place_logits: (T, NUM_PLACE_VALUES) logits for a single sequence
        eq_logits: (NUM_EQ_TYPES,) logits for equation type
        input_pos_size: total padded size for flat position arrays

    Returns:
        Dict with input_positions, input_abacus (flat), and equation_type.
    """
    device = role_logits.device
    roles = role_logits.argmax(-1)    # (T,)
    places = place_logits.argmax(-1)  # (T,)

    # Equation type: argmax over first 5 classes (kinematics types only)
    eq_type = eq_logits[:5].argmax().item()

    # For each group (roles 3-7): collect positions, sort by place-value descending
    flat_positions = torch.full((input_pos_size,), -1, dtype=torch.long, device=device)
    flat_abacus = torch.zeros(input_pos_size, dtype=torch.long, device=device)

    for gi in range(MAX_INPUT_GROUPS):
        role_id = ROLE_KIN_GROUP_0 + gi
        if role_id >= NUM_ROLES:
            break
        mask = roles == role_id
        positions = torch.where(mask)[0]
        if len(positions) > 0:
            significances = places[positions]
            order = significances.argsort(descending=True)
            positions = positions[order]
            significances = significances[order]
            abacus = significances + 1
        else:
            positions = torch.tensor([], dtype=torch.long, device=device)
            abacus = torch.tensor([], dtype=torch.long, device=device)

        start = gi * MAX_DIGITS_PER_GROUP
        n = min(len(positions), MAX_DIGITS_PER_GROUP)
        if n > 0:
            flat_positions[start:start + n] = positions[:n]
            flat_abacus[start:start + n] = abacus[:n]

    return {
        "input_positions": flat_positions,
        "input_abacus": flat_abacus,
        "equation_type": torch.tensor(eq_type, dtype=torch.long, device=device),
    }
