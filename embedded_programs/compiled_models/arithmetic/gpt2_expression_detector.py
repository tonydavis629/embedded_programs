"""
Learned expression detector for arithmetic programs.

ExpressionDetector predicts token roles (NONE, DIGIT, OPERATOR, RESULT),
place-values, and operator types from transformer hidden states. At inference
this replaces all ground-truth metadata dependencies — operand positions, ops,
and result positions are extracted directly from hidden states.

Follows the OperandDetector pattern from Spirit20 but extended to handle
multi-operand expressions with operator classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    parse_expression,
    collect_leaves,
    _count_ops,
    BinOp,
    Num,
)
from embedded_programs.data.arithmetic import (
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
    _linearize_ops,
)
from embedded_programs.embeddings.abacus import compute_abacus_positions, MAX_ABACUS_POSITIONS

# Role constants for ExpressionDetector (input-side only)
ROLE_NONE = 0
ROLE_DIGIT = 1
ROLE_OPERATOR = 2
NUM_ROLES = 3

# Kept for backward compat in diagnostic_probe imports
ROLE_RESULT = 3

NUM_PLACE_VALUES = MAX_ABACUS_POSITIONS  # abacus values can be up to 128
NUM_SIGNIFICANCE_CLASSES = 8  # significance 0-7 (covers OUT_WIDTH=7)
NUM_OP_TYPES = 4  # ADD, SUB, MUL, DIV


class ExpressionDetector(nn.Module):
    """Three-head classifier on a shared backbone — input parsing only.

    Predicts per-token:
      - role: NONE / DIGIT / OPERATOR  (no RESULT — see ResultPositionPredictor)
      - place_value: significance for DIGIT tokens
      - op_type: ADD / SUB / MUL / DIV for OPERATOR tokens
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU())
        self.role_head = nn.Linear(128, NUM_ROLES)
        self.place_head = nn.Linear(128, NUM_SIGNIFICANCE_CLASSES)
        self.op_head = nn.Linear(128, NUM_OP_TYPES)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (B, T, hidden_dim)
        Returns:
            role_logits:  (B, T, NUM_ROLES)
            place_logits: (B, T, NUM_PLACE_VALUES)
            op_logits:    (B, T, NUM_OP_TYPES)
        """
        features = self.shared(hidden_states)
        return self.role_head(features), self.place_head(features), self.op_head(features)


class ResultPositionPredictor(nn.Module):
    """Dedicated network for predicting where the program's output should be written.

    Separate from ExpressionDetector so it can focus exclusively on learning
    result token positions from the ground-truth answer signal.

    Two heads on a private backbone:
      - is_result: binary per-token classification (not_result / is_result)
      - place_head: place-value significance at result positions
    """

    IS_NOT_RESULT = 0
    IS_RESULT = 1

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU())
        self.is_result_head = nn.Linear(128, 2)
        self.place_head = nn.Linear(128, NUM_SIGNIFICANCE_CLASSES)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (B, T, hidden_dim)
        Returns:
            result_logits: (B, T, 2) — binary is_result classification
            place_logits:  (B, T, NUM_PLACE_VALUES)
        """
        features = self.shared(hidden_states)
        return self.is_result_head(features), self.place_head(features)


def expression_detector_loss(
    detector: ExpressionDetector,
    hidden_states: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Supervised loss for the expression detector (input-side only).

    Builds per-token targets from batch metadata:
      - DIGIT roles from input_positions
      - OPERATOR roles from operator_positions
      - Place targets from input_abacus (DIGIT tokens only)
      - Op type targets from operator_types at OPERATOR positions
    """
    device = hidden_states.device
    is_arith = batch["is_general_arithmetic"]
    if not is_arith.any():
        return torch.tensor(0.0, device=device)

    B, T, _ = hidden_states.shape
    role_logits, place_logits, op_logits = detector(hidden_states.detach())

    # Build targets: default ROLE_NONE, place -100 (ignore), op -100 (ignore)
    role_targets = torch.zeros(B, T, dtype=torch.long, device=device)  # ROLE_NONE
    place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)
    op_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

    active = torch.where(is_arith)[0]
    for bi in active.tolist():
        # DIGIT positions from input_positions + input_abacus
        # Recover significance by subtracting per-operand min (beta)
        input_pos = batch["input_positions"][bi]
        input_ab = batch["input_abacus"][bi]
        n_op = int(batch["num_operands"][bi].item())
        for oi in range(n_op):
            start = oi * MAX_DIGITS_PER_OPERAND
            valid = []
            for di in range(MAX_DIGITS_PER_OPERAND):
                j = start + di
                if j < input_pos.size(0):
                    p, ab = int(input_pos[j].item()), int(input_ab[j].item())
                    if 0 <= p < T:
                        valid.append((j, p, ab))
            if not valid:
                continue
            beta = min(v[2] for v in valid)
            for j, p, ab in valid:
                role_targets[bi, p] = ROLE_DIGIT
                place_targets[bi, p] = ab - beta  # significance

        # OPERATOR positions from operator_positions + operator_types
        op_pos = batch["operator_positions"][bi]
        op_typ = batch["operator_types"][bi]
        for j in range(op_pos.size(0)):
            p = int(op_pos[j].item())
            if 0 <= p < T:
                role_targets[bi, p] = ROLE_OPERATOR
                ot = int(op_typ[j].item())
                if 0 <= ot < NUM_OP_TYPES:
                    op_targets[bi, p] = ot

    # Mask to only compute loss on arithmetic examples
    arith_mask = is_arith.unsqueeze(1).expand(B, T)  # (B, T)

    # Role loss (all positions in arithmetic examples)
    role_loss = F.cross_entropy(
        role_logits[arith_mask].view(-1, NUM_ROLES),
        role_targets[arith_mask].view(-1),
    )

    # Place loss (only DIGIT positions)
    place_valid = arith_mask & (place_targets >= 0)
    if place_valid.any():
        place_loss = F.cross_entropy(
            place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES),
            place_targets[place_valid].view(-1),
        )
    else:
        place_loss = torch.tensor(0.0, device=device)

    # Op type loss (only OPERATOR positions)
    op_valid = arith_mask & (op_targets >= 0)
    if op_valid.any():
        op_loss = F.cross_entropy(
            op_logits[op_valid].view(-1, NUM_OP_TYPES),
            op_targets[op_valid].view(-1),
        )
    else:
        op_loss = torch.tensor(0.0, device=device)

    return role_loss + place_loss + op_loss


def expression_detector_loss_detailed(
    detector: ExpressionDetector,
    hidden_states: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Like expression_detector_loss but returns per-component breakdown."""
    device = hidden_states.device
    zero = torch.tensor(0.0, device=device)
    is_arith = batch["is_general_arithmetic"]
    if not is_arith.any():
        return {"det_total": zero, "det_role_loss": zero, "det_place_loss": zero, "det_op_loss": zero,
                "det_place_target_mean": zero, "det_place_target_std": zero,
                "det_place_pred_entropy": zero, "det_n_place_tokens": zero}

    B, T, _ = hidden_states.shape
    role_logits, place_logits, op_logits = detector(hidden_states.detach())

    role_targets = torch.zeros(B, T, dtype=torch.long, device=device)
    place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)
    op_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

    active = torch.where(is_arith)[0]
    for bi in active.tolist():
        input_pos = batch["input_positions"][bi]
        input_ab = batch["input_abacus"][bi]
        n_op = int(batch["num_operands"][bi].item())
        for oi in range(n_op):
            start = oi * MAX_DIGITS_PER_OPERAND
            valid = []
            for di in range(MAX_DIGITS_PER_OPERAND):
                j = start + di
                if j < input_pos.size(0):
                    p, ab = int(input_pos[j].item()), int(input_ab[j].item())
                    if 0 <= p < T:
                        valid.append((j, p, ab))
            if not valid:
                continue
            beta = min(v[2] for v in valid)
            for j, p, ab in valid:
                role_targets[bi, p] = ROLE_DIGIT
                place_targets[bi, p] = ab - beta  # significance

        op_pos = batch["operator_positions"][bi]
        op_typ = batch["operator_types"][bi]
        for j in range(op_pos.size(0)):
            p = int(op_pos[j].item())
            if 0 <= p < T:
                role_targets[bi, p] = ROLE_OPERATOR
                ot = int(op_typ[j].item())
                if 0 <= ot < NUM_OP_TYPES:
                    op_targets[bi, p] = ot

    arith_mask = is_arith.unsqueeze(1).expand(B, T)
    role_loss = F.cross_entropy(role_logits[arith_mask].view(-1, NUM_ROLES), role_targets[arith_mask].view(-1))

    place_valid = arith_mask & (place_targets >= 0)
    if place_valid.any():
        pt = place_targets[place_valid].view(-1).float()
        place_loss = F.cross_entropy(place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES), place_targets[place_valid].view(-1))
        probs = F.softmax(place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES), dim=-1)
        entropy = -(probs * (probs + 1e-10).log()).sum(-1).mean()
        place_target_mean = pt.mean()
        place_target_std = pt.std() if pt.numel() > 1 else zero
        n_place_tokens = torch.tensor(float(pt.numel()), device=device)
    else:
        place_loss = zero
        entropy = zero
        place_target_mean = zero
        place_target_std = zero
        n_place_tokens = zero

    op_valid = arith_mask & (op_targets >= 0)
    if op_valid.any():
        op_loss = F.cross_entropy(op_logits[op_valid].view(-1, NUM_OP_TYPES), op_targets[op_valid].view(-1))
    else:
        op_loss = zero

    return {
        "det_total": role_loss + place_loss + op_loss,
        "det_role_loss": role_loss,
        "det_place_loss": place_loss,
        "det_op_loss": op_loss,
        "det_place_target_mean": place_target_mean,
        "det_place_target_std": place_target_std,
        "det_place_pred_entropy": entropy,
        "det_n_place_tokens": n_place_tokens,
    }


def result_predictor_loss_detailed(
    predictor: ResultPositionPredictor,
    hidden_states: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Like result_predictor_loss but returns per-component breakdown."""
    device = hidden_states.device
    zero = torch.tensor(0.0, device=device)
    is_arith = batch["is_general_arithmetic"]
    if not is_arith.any():
        return {"rp_total": zero, "rp_is_result_loss": zero, "rp_place_loss": zero,
                "rp_place_target_mean": zero, "rp_place_target_std": zero,
                "rp_place_pred_entropy": zero, "rp_n_place_tokens": zero}

    B, T, _ = hidden_states.shape
    result_logits, place_logits = predictor(hidden_states.detach())

    result_targets = torch.zeros(B, T, dtype=torch.long, device=device)
    place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

    active = torch.where(is_arith)[0]
    for bi in active.tolist():
        pred_pos = batch["prediction_positions"][bi]
        res_ab = batch["result_abacus"][bi]
        valid = []
        for j in range(pred_pos.size(0)):
            p = int(pred_pos[j].item())
            ab = int(res_ab[j].item())
            if 0 <= p < T:
                valid.append((j, p, ab))
        if valid:
            beta = min(v[2] for v in valid)
            for j, p, ab in valid:
                result_targets[bi, p] = ResultPositionPredictor.IS_RESULT
                place_targets[bi, p] = ab - beta  # significance

    arith_mask = is_arith.unsqueeze(1).expand(B, T)

    result_loss = F.cross_entropy(result_logits[arith_mask].view(-1, 2), result_targets[arith_mask].view(-1))

    place_valid = arith_mask & (place_targets >= 0)
    if place_valid.any():
        pt = place_targets[place_valid].view(-1).float()
        place_loss = F.cross_entropy(place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES), place_targets[place_valid].view(-1))
        probs = F.softmax(place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES), dim=-1)
        entropy = -(probs * (probs + 1e-10).log()).sum(-1).mean()
        place_target_mean = pt.mean()
        place_target_std = pt.std() if pt.numel() > 1 else zero
        n_place_tokens = torch.tensor(float(pt.numel()), device=device)
    else:
        place_loss = zero
        entropy = zero
        place_target_mean = zero
        place_target_std = zero
        n_place_tokens = zero

    return {
        "rp_total": result_loss + place_loss,
        "rp_is_result_loss": result_loss,
        "rp_place_loss": place_loss,
        "rp_place_target_mean": place_target_mean,
        "rp_place_target_std": place_target_std,
        "rp_place_pred_entropy": entropy,
        "rp_n_place_tokens": n_place_tokens,
    }


def result_predictor_loss(
    predictor: ResultPositionPredictor,
    hidden_states: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Supervised loss for the dedicated result position predictor.

    Trained exclusively on ground-truth answer token positions:
      - Binary target: is_result at prediction_positions, not_result elsewhere
      - Place target: result_abacus at result positions
    """
    device = hidden_states.device
    is_arith = batch["is_general_arithmetic"]
    if not is_arith.any():
        return torch.tensor(0.0, device=device)

    B, T, _ = hidden_states.shape
    result_logits, place_logits = predictor(hidden_states.detach())

    # Build targets
    result_targets = torch.zeros(B, T, dtype=torch.long, device=device)  # IS_NOT_RESULT
    place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

    active = torch.where(is_arith)[0]
    for bi in active.tolist():
        pred_pos = batch["prediction_positions"][bi]
        res_ab = batch["result_abacus"][bi]
        valid = []
        for j in range(pred_pos.size(0)):
            p = int(pred_pos[j].item())
            ab = int(res_ab[j].item())
            if 0 <= p < T:
                valid.append((j, p, ab))
        if valid:
            beta = min(v[2] for v in valid)
            for j, p, ab in valid:
                result_targets[bi, p] = ResultPositionPredictor.IS_RESULT
                place_targets[bi, p] = ab - beta  # significance

    arith_mask = is_arith.unsqueeze(1).expand(B, T)

    # Binary result classification loss
    result_loss = F.cross_entropy(
        result_logits[arith_mask].view(-1, 2),
        result_targets[arith_mask].view(-1),
    )

    # Place loss at result positions only
    place_valid = arith_mask & (place_targets >= 0)
    if place_valid.any():
        place_loss = F.cross_entropy(
            place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES),
            place_targets[place_valid].view(-1),
        )
    else:
        place_loss = torch.tensor(0.0, device=device)

    return result_loss + place_loss


def extract_input_from_detector(
    role_logits: torch.Tensor,
    place_logits: torch.Tensor,
    op_logits: torch.Tensor,
    op_override: int | list[int] | None = None,
) -> dict[str, list] | None:
    """Extract operand positions and ops from ExpressionDetector outputs.

    Works on a single sequence (no batch dim).

    Args:
        role_logits:  (T, NUM_ROLES) — from ExpressionDetector
        place_logits: (T, NUM_PLACE_VALUES) — from ExpressionDetector
        op_logits:    (T, NUM_OP_TYPES) — from ExpressionDetector
        op_override:  single op code or list of op codes to fill missing
                      operator slots (e.g. from OperationClassifier)

    Returns:
        dict with input_positions, input_abacus, expression_ops, num_operands,
        num_ops, or None if insufficient structure found.
    """
    roles = role_logits.argmax(-1)   # (T,)
    places = place_logits.argmax(-1)  # (T,)
    ops = op_logits.argmax(-1)        # (T,)

    T = roles.size(0)

    # --- Group DIGIT tokens into operands ---
    # Allow gaps of up to 1 NONE token between consecutive DIGITs (handles
    # tokenizers like Llama where space tokens are inserted between digits).
    # Break groups on OPERATOR tokens regardless of gap size.
    # When op_override is a list, OPERATOR tokens may be false positives —
    # ignore them as group boundaries and only split on NONE gaps.
    operands: list[list[tuple[int, int]]] = []  # list of [(pos, abacus_val), ...]
    current_operand: list[tuple[int, int]] = []
    gap = 0
    ignore_op_boundaries = isinstance(op_override, list) and len(op_override) > 0
    for t in range(T):
        if roles[t] == ROLE_DIGIT:
            current_operand.append((t, int(places[t].item())))
            gap = 0
        elif roles[t] == ROLE_OPERATOR and not ignore_op_boundaries:
            if current_operand:
                operands.append(current_operand)
                current_operand = []
            gap = 0
        else:
            gap += 1
            if gap > 1 and current_operand:
                operands.append(current_operand)
                current_operand = []
    if current_operand:
        operands.append(current_operand)

    if not operands:
        return None

    # --- Collect operator tokens (in order) ---
    operator_tokens: list[tuple[int, int]] = []  # (position, op_type)
    for t in range(T):
        if roles[t] == ROLE_OPERATOR:
            operator_tokens.append((t, int(ops[t].item())))

    # Need at least: num_operands - 1 operators for a valid expression
    n_operands = min(len(operands), MAX_OPERANDS)
    n_ops_needed = n_operands - 1
    if len(operator_tokens) < n_ops_needed:
        if op_override is not None and len(operands) >= 2:
            # Normalize to list
            if isinstance(op_override, int):
                op_override_list = [op_override]
            else:
                op_override_list = list(op_override)
            # Fill missing operator slots from op_override list
            existing = len(operator_tokens)
            for fill_i in range(existing, n_ops_needed):
                override_idx = fill_i - existing
                if override_idx < len(op_override_list):
                    op_code = op_override_list[override_idx]
                else:
                    # Repeat last override if list is shorter than needed
                    op_code = op_override_list[-1]
                operator_tokens.append((0, op_code))
            # If we still don't have enough (shouldn't happen), truncate
            if len(operator_tokens) < n_ops_needed:
                n_operands = len(operator_tokens) + 1
                n_ops_needed = n_operands - 1
        else:
            # Truncate operands to match available operators + 1
            n_operands = len(operator_tokens) + 1
            n_ops_needed = n_operands - 1

    if n_operands == 0:
        return None

    operands = operands[:n_operands]
    operator_tokens = operator_tokens[:n_ops_needed]

    # --- Build input_positions and input_abacus ---
    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    for oi, digit_list in enumerate(operands):
        # Sort by place value (descending significance) for consistent ordering
        digit_list_sorted = sorted(digit_list, key=lambda x: x[1], reverse=True)
        for di, (pos, ab_val) in enumerate(digit_list_sorted):
            if di >= MAX_DIGITS_PER_OPERAND:
                break
            slot = oi * MAX_DIGITS_PER_OPERAND + di
            input_positions[slot] = pos
            input_abacus[slot] = ab_val + 1  # significance → abacus with β=1

    # --- Build expression_ops ---
    op_code_to_char = {OP_ADD: '+', OP_SUB: '-', OP_MUL: '*', OP_DIV: '/'}

    # When op_override is a list (multi-op word problem path), build a
    # left-associative AST to match how training data was generated
    # (_build_multi_op_ast).  parse_expression() applies standard operator
    # precedence which disagrees with the left-associative training order.
    if isinstance(op_override, list) and len(op_override) > 0:
        node = Num(0)
        for i in range(n_ops_needed):
            _, op_type = operator_tokens[i]
            node = BinOp(op_code_to_char.get(op_type, '+'), node, Num(i + 1))
        ast = node
    else:
        expr_tokens: list[str] = []
        for i in range(n_operands):
            expr_tokens.append(str(i))  # placeholder value
            if i < n_ops_needed:
                _, op_type = operator_tokens[i]
                expr_tokens.append(op_code_to_char.get(op_type, '+'))
        ast = parse_expression(expr_tokens)

    linearized = _linearize_ops(ast, n_operands)

    expression_ops: list[list[int]] = []
    for op_code, left_idx, right_idx, target_idx in linearized:
        expression_ops.append([op_code, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    return {
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "expression_ops": expression_ops,
        "num_operands": n_operands,
        "num_ops": len(linearized),
    }


def extract_result_positions(
    result_logits: torch.Tensor,
    result_place_logits: torch.Tensor,
) -> dict[str, list] | None:
    """Extract result token positions from ResultPositionPredictor outputs.

    Works on a single sequence (no batch dim).

    Args:
        result_logits:       (T, 2) — from ResultPositionPredictor
        result_place_logits: (T, NUM_PLACE_VALUES) — from ResultPositionPredictor

    Returns:
        dict with prediction_positions, result_abacus, or None if no result
        positions found.
    """
    is_result = result_logits.argmax(-1)  # (T,)
    result_places = result_place_logits.argmax(-1)  # (T,)

    T = is_result.size(0)

    result_tokens: list[tuple[int, int]] = []  # (pos, place_value)
    for t in range(T):
        if is_result[t] == ResultPositionPredictor.IS_RESULT:
            result_tokens.append((t, int(result_places[t].item())))

    if not result_tokens:
        return None

    # Sort by place value descending (most significant first)
    result_tokens.sort(key=lambda x: x[1], reverse=True)
    prediction_positions = [pos for pos, _ in result_tokens[:OUT_WIDTH]]
    while len(prediction_positions) < OUT_WIDTH:
        prediction_positions.append(-1)

    result_abacus = [ab + 1 for _, ab in result_tokens[:OUT_WIDTH]]  # significance → abacus with β=1
    while len(result_abacus) < OUT_WIDTH:
        result_abacus.append(0)

    return {
        "prediction_positions": prediction_positions,
        "result_abacus": result_abacus,
    }


def extract_from_detector(
    role_logits: torch.Tensor,
    place_logits: torch.Tensor,
    op_logits: torch.Tensor,
    result_logits: torch.Tensor,
    result_place_logits: torch.Tensor,
) -> dict[str, list] | None:
    """Extract operand positions, ops, and result positions from detector/predictor.

    Thin wrapper calling extract_input_from_detector and extract_result_positions.

    Works on a single sequence (no batch dim).
    """
    input_ctx = extract_input_from_detector(role_logits, place_logits, op_logits)
    if input_ctx is None:
        return None

    result_ctx = extract_result_positions(result_logits, result_place_logits)
    if result_ctx is None:
        # Fill with defaults
        prediction_positions = [-1] * OUT_WIDTH
        result_abacus = [0] * OUT_WIDTH
    else:
        prediction_positions = result_ctx["prediction_positions"]
        result_abacus = result_ctx["result_abacus"]

    return {
        **input_ctx,
        "prediction_positions": prediction_positions,
        "result_abacus": result_abacus,
    }
