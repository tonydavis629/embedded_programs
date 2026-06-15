"""
Bridge between GPT-2 hidden states and the Physics symbolic solver.

Architecture: encoder at layer 1 (read-only), decoder at layer 11 (writes
residual). The encoder runs learned detectors (router, role nets, digit
classifier) and the frozen solver. The decoder blends solver-informed
residuals into hidden states so the LM head produces correct digit tokens.

Encoder components (layer 1, read-only):
- **EquationRouter**: cross-attention pooling + MLP → 16-class logits.
- **InputRoleNet**: per-token input digit role classifier (25 classes).
- **OutputRoleNet**: per-token output digit position classifier (7 classes).
- **Deterministic AbacusComputer**: reconstructs abacus from role predictions.
- **Digit classifier**: reads input digits via abacus embeddings.
- **Frozen solver**: PhysicsProgram.solve() → 6 output digits.

Decoder component (layer 11 input, writes residual):
- **SolverDecoder**: blends digit/position embeddings + hidden state through
  a gated MLP to produce a residual added to hidden states.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.physics.physics import (
    PhysicsProgram,
    PhysicsSciProgram,
    EQ_INPUT_MAP,
    SCI_EQ_INPUT_MAP,
    SCI_EQ_TYPES,
    ALL_EQ_TYPES,
    EQ_V_UAT,
    EQ_S_UAT,
    EQ_FMA,
    EQ_PMV,
    EQ_WFD,
    EQ_PWT,
    EQ_QMCDT,
    EQ_QML,
    EQ_VIR,
    EQ_PVI,
    EQ_BUOYANCY,
    EQ_HYDROSTATIC,
    EQ_THIN_LENS,
    EQ_MALUS,
    EQ_DOUBLE_SLIT,
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    EXPONENT_SIGN,
    SCI_DIGITS_PER_GROUP,
    SCI_MAX_INPUT_GROUPS,
    SCI_INPUT_POS_SIZE,
    SCI_OUT_WIDTH,
    OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    EXPONENT_ABACUS_OFFSET,
    NUM_EQ_CLASSES,
    NUM_INPUT_ROLES,
    NUM_OUTPUT_ROLES,
    SCI_NUM_INPUT_ROLES,
    SCI_NUM_OUTPUT_ROLES,
    EQ_INPUT_WIDTHS,
    SIMPLE_EQ_TYPES,
    digits_to_number,
    number_to_digits,
    compute_abacus_from_role as _shared_compute_abacus_from_role,
    reconstruct_positions as _shared_reconstruct_positions,
    reconstruct_sci_positions as _shared_reconstruct_sci_positions,
    compute_sci_abacus_from_role as _shared_compute_sci_abacus_from_role,
)
from embedded_programs.constants import GPT2_DIM
from embedded_programs.embeddings.abacus import AbacusEmbedding, ABACUS_DIM

# NUM_ROLES includes both input and output roles (legacy, used by TokenRoleNet).
NUM_ROLES = 1 + MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP + OUT_WIDTH  # 1+24+6=31


# ---------------------------------------------------------------------------
# EquationRouter
# ---------------------------------------------------------------------------

class EquationRouter(nn.Module):
    """Predicts which of 15 physics equations (or "none") a sequence represents.

    Uses a learned query vector to perform cross-attention pooling over hidden
    states, then feeds the resulting 768-dim vector through a 2-layer MLP to
    produce 16-class logits.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.pool_query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_EQ_CLASSES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return (B, NUM_EQ_CLASSES) logits.

        Args:
            hidden_states: (B, T, D) hidden states from the transformer.
            attention_mask: (B, T) with 1 for real tokens and 0 for padding.
        """
        # Cross-attention pooling: query @ hidden_states.T -> softmax -> weighted sum
        # scores: (B, T)
        scores = torch.einsum("d,btd->bt", self.pool_query, hidden_states)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        pooled = torch.einsum("bt,btd->bd", weights, hidden_states)  # (B, D)
        return self.net(pooled)  # (B, 16)


# ---------------------------------------------------------------------------
# TokenRoleNet
# ---------------------------------------------------------------------------

class TokenRoleNet(nn.Module):
    """Per-token classifier that assigns one of 31 roles to each token.

    Roles:
        0: not a relevant digit
        1–24: input digit — role = 1 + group*3 + position_in_group
        25–30: output digit position 0–5

    Conditioned on equation type via a 32-dim embedding concatenated to each
    token's hidden state before the 2-layer MLP.

    .. deprecated:: Use InputRoleNet and OutputRoleNet instead.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM, eq_embed_dim: int = 32):
        super().__init__()
        self.eq_embed = nn.Embedding(NUM_EQ_CLASSES, eq_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + eq_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_ROLES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, eq_type: torch.Tensor) -> torch.Tensor:
        """Return (B, T, NUM_ROLES) logits."""
        B, T, _D = hidden_states.shape
        eq_emb = self.eq_embed(eq_type.clamp(0, NUM_EQ_CLASSES - 1))
        eq_emb_expanded = eq_emb.unsqueeze(1).expand(B, T, -1)
        combined = torch.cat([hidden_states, eq_emb_expanded], dim=-1)
        return self.net(combined)


class InputRoleNet(nn.Module):
    """Per-token classifier for input digit roles.

    Roles: 0=not input, 1–24=input digit (group*3+pos).
    Conditioned on equation type via a learned embedding.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM, eq_embed_dim: int = 32):
        super().__init__()
        self.eq_embed = nn.Embedding(NUM_EQ_CLASSES, eq_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + eq_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_INPUT_ROLES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, eq_type: torch.Tensor) -> torch.Tensor:
        """Return (B, T, NUM_INPUT_ROLES) logits."""
        B, T, _D = hidden_states.shape
        eq_emb = self.eq_embed(eq_type.clamp(0, NUM_EQ_CLASSES - 1))
        eq_emb_expanded = eq_emb.unsqueeze(1).expand(B, T, -1)
        combined = torch.cat([hidden_states, eq_emb_expanded], dim=-1)
        return self.net(combined)


class OutputRoleNet(nn.Module):
    """Per-token classifier for output digit positions.

    Roles: 0=not output, 1–6=output digit position 0–5.
    Conditioned on equation type via a learned embedding.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM, eq_embed_dim: int = 32):
        super().__init__()
        self.eq_embed = nn.Embedding(NUM_EQ_CLASSES, eq_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + eq_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_OUTPUT_ROLES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, eq_type: torch.Tensor) -> torch.Tensor:
        """Return (B, T, NUM_OUTPUT_ROLES) logits."""
        B, T, _D = hidden_states.shape
        eq_emb = self.eq_embed(eq_type.clamp(0, NUM_EQ_CLASSES - 1))
        eq_emb_expanded = eq_emb.unsqueeze(1).expand(B, T, -1)
        combined = torch.cat([hidden_states, eq_emb_expanded], dim=-1)
        return self.net(combined)


# Shared helpers — delegate to compiled_models.physics.physics
compute_abacus_from_role = _shared_compute_abacus_from_role
reconstruct_positions = _shared_reconstruct_positions
reconstruct_sci_positions = _shared_reconstruct_sci_positions
compute_sci_abacus_from_role = _shared_compute_sci_abacus_from_role


# ---------------------------------------------------------------------------
# FrozenPhysicsProgram — learned interface + frozen solver
# ---------------------------------------------------------------------------

class FrozenPhysicsProgram(nn.Module):
    """Learned encoder wrapped around the frozen PhysicsProgram solver.

    The encoder reads hidden states at layer 1 to detect equation type,
    input/output roles, read digits, and run the solver. Results are stored
    in a solver_state dict consumed by SolverDecoder at layer 11.

    Always runs on learned detector output. During training, ground truth positions
    provide dual-read supervision for the encoder.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(hidden_dim + ABACUS_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.transformer = PhysicsProgram()

        # Learned detectors
        self.router = EquationRouter(hidden_dim=hidden_dim)
        self.input_role_net = InputRoleNet(hidden_dim=hidden_dim)
        self.output_role_net = OutputRoleNet(hidden_dim=hidden_dim)

        # Cached outputs for loss computation
        self.last_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_gt_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_output_digits: dict[int, list[int]] | None = None
        self.last_router_logits: torch.Tensor | None = None
        self.last_input_role_logits: torch.Tensor | None = None
        self.last_output_role_logits: torch.Tensor | None = None
        self.last_prediction_positions: torch.Tensor | None = None

    # -----------------------------------------------------------------------
    # Digit reading (unchanged from original)
    # -----------------------------------------------------------------------

    def _classify_digit(self, hidden: torch.Tensor, abacus_pos: int) -> torch.Tensor:
        ab_input = torch.tensor([abacus_pos], device=hidden.device, dtype=torch.long)
        ab_emb = self.abacus(ab_input).squeeze(0)
        combined = torch.cat([hidden, ab_emb], dim=-1)
        return self.digit_classifier(combined.unsqueeze(0)).squeeze(0)

    def _read_digits_abacus(
        self,
        hidden_states: torch.Tensor,
        positions: list[int],
        abacus_positions: list[int],
    ) -> tuple[list[int], dict[int, torch.Tensor]]:
        digits = []
        logits_map = {}
        seq_len = hidden_states.size(0)
        for pos, ab_pos in zip(positions, abacus_positions):
            if pos < 0 or pos >= seq_len:
                break
            logits = self._classify_digit(hidden_states[pos].float(), ab_pos)
            digits.append(int(logits.argmax().item()))
            logits_map[pos * 1000 + ab_pos] = logits
        return digits, logits_map

    # -----------------------------------------------------------------------
    # Solver execution (unchanged from original)
    # -----------------------------------------------------------------------

    def _run_program(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat,
        input_abacus_flat,
        prediction_positions,
        eq_type: int,
    ):
        """Extract input digits, run the solver, return results."""
        encoder_logits_map: dict[int, torch.Tensor] = {}
        input_groups = []
        for gi in range(MAX_INPUT_GROUPS):
            start = gi * MAX_DIGITS_PER_GROUP
            positions = [
                int(input_positions_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_GROUP)
            ]
            abacus_pos = [
                int(input_abacus_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_GROUP)
            ]
            valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
            if valid_pos:
                valid_p = [v[0] for v in valid_pos]
                valid_a = [v[1] for v in valid_pos]
                digits, lm = self._read_digits_abacus(hidden_states, valid_p, valid_a)
                encoder_logits_map.update(lm)
                input_groups.append(digits)
            else:
                input_groups.append([])

        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]
        if not p_pos:
            return encoder_logits_map, {}, []

        vals = []
        for dg in input_groups:
            vals.append(digits_to_number(dg) if dg else 0)

        if eq_type < 0 or eq_type not in EQ_INPUT_MAP:
            return encoder_logits_map, {}, []

        input_names, _, _ = EQ_INPUT_MAP[eq_type]
        input_values = vals[:len(input_names)]

        if eq_type == 13:
            if len(input_values) >= 2:
                input_values[1] = input_values[1] / 100.0

        result_float = self.transformer.solve(eq_type, input_values)
        result = max(0, int(round(result_float)))

        # Variable-width: match the number of valid prediction positions
        n_valid = sum(1 for p in p_pos if p >= 0 and p < hidden_states.size(0))
        width = max(n_valid, len(str(result)))
        out_digits = number_to_digits(result, width)

        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p >= 0 and p < hidden_states.size(0)]
        for digit, pos in zip(out_digits[: len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, out_digits

    # -----------------------------------------------------------------------
    # Supervision helper
    # -----------------------------------------------------------------------

    def _read_digits_for_supervision(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """Read digits at ground truth positions, returning only logits for supervision."""
        logits_map: dict[int, torch.Tensor] = {}
        for gi in range(MAX_INPUT_GROUPS):
            start = gi * MAX_DIGITS_PER_GROUP
            positions = [int(input_positions_flat[start + j].item()) for j in range(MAX_DIGITS_PER_GROUP)]
            abacus_pos = [int(input_abacus_flat[start + j].item()) for j in range(MAX_DIGITS_PER_GROUP)]
            valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
            if valid_pos:
                valid_p = [v[0] for v in valid_pos]
                valid_a = [v[1] for v in valid_pos]
                _, lm = self._read_digits_abacus(hidden_states, valid_p, valid_a)
                logits_map.update(lm)
        return logits_map

    # -----------------------------------------------------------------------
    # Always-learned forward
    # -----------------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: dict[str, Any] | None,
        solver_state: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Run the encoder: detect equation, roles, read digits, run solver.

        Results are stored in solver_state (shared with SolverDecoder).
        Hidden states pass through unmodified.
        """
        if context is None:
            self._clear_cache()
            return hidden_states

        is_phys = context.get("is_physics")
        if is_phys is None or not bool(is_phys.any().item()):
            self._clear_cache()
            return hidden_states

        batch_first = True
        batch_size = int(is_phys.shape[0])
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            batch_first = False
        work = hidden_states if batch_first else hidden_states.transpose(0, 1)

        self.last_encoder_logits = {}
        self.last_gt_encoder_logits = {}
        self.last_output_digits = {}

        attention_mask = context.get("attention_mask")

        # 1. Router predicts equation type
        self.last_router_logits = self.router(work.float(), attention_mask)  # (B, 16)
        eq_pred = self.last_router_logits.argmax(dim=-1)  # (B,) class 0–15

        # 2. Role nets predict token roles using learned equation type
        self.last_input_role_logits = self.input_role_net(work.float(), eq_pred)  # (B, T, 25)
        self.last_output_role_logits = self.output_role_net(work.float(), eq_pred)  # (B, T, 7)
        input_role_pred = self.last_input_role_logits.argmax(dim=-1)   # (B, T)
        output_role_pred = self.last_output_role_logits.argmax(dim=-1)  # (B, T)

        # 3. Reconstruct positions from learned roles
        eq_type_list = [max(0, int(eq_pred[bi].item()) - 1) for bi in range(batch_size)]
        input_positions, prediction_positions = reconstruct_positions(
            input_role_pred, output_role_pred, eq_type_list
        )
        input_abacus = compute_abacus_from_role(eq_type_list, input_role_pred)

        self.last_prediction_positions = prediction_positions

        # 4. Run solver on learned positions
        solver_digits: dict[int, list[int]] = {}
        for bi in range(batch_size):
            eq_class = int(eq_pred[bi].item())
            if eq_class == 0:
                continue
            eq_type = eq_class - 1

            # Read input digits from hidden states using detected positions
            encoder_logits_map: dict[int, torch.Tensor] = {}
            input_groups = []
            for gi in range(MAX_INPUT_GROUPS):
                start = gi * MAX_DIGITS_PER_GROUP
                positions = [int(input_positions[bi, start + j].item()) for j in range(MAX_DIGITS_PER_GROUP)]
                abacus_pos = [int(input_abacus[bi, start + j].item()) for j in range(MAX_DIGITS_PER_GROUP)]
                valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
                if valid_pos:
                    valid_p = [v[0] for v in valid_pos]
                    valid_a = [v[1] for v in valid_pos]
                    digits, lm = self._read_digits_abacus(work[bi], valid_p, valid_a)
                    encoder_logits_map.update(lm)
                    input_groups.append(digits)
                else:
                    input_groups.append([])

            self.last_encoder_logits[bi] = encoder_logits_map

            # Compute input values and run solver
            vals = [digits_to_number(dg) if dg else 0 for dg in input_groups]
            if eq_type not in EQ_INPUT_MAP:
                continue
            input_names, _, _ = EQ_INPUT_MAP[eq_type]
            input_values = vals[:len(input_names)]
            if eq_type == 13 and len(input_values) >= 2:
                input_values[1] = input_values[1] / 100.0

            result_float = self.transformer.solve(eq_type, input_values)
            result = max(0, int(round(result_float)))
            # Variable-width: use natural digit count
            out_digits = number_to_digits(result)
            self.last_output_digits[bi] = out_digits
            solver_digits[bi] = out_digits

        # 5. Dual-read: if ground truth positions available, also read digits there
        #    for encoder supervision loss, AND run the solver at ground truth positions
        #    to populate solver_digits for the decoder (learned router may miss examples).
        if "input_positions" in context:
            active = torch.where(is_phys)[0].tolist()
            for bi in active:
                gt_logits_map = self._read_digits_for_supervision(
                    work[bi], context["input_positions"][bi], context["input_abacus"][bi]
                )
                self.last_gt_encoder_logits[bi] = gt_logits_map

                # If the learned router missed this example, run solver at ground truth positions
                if bi not in solver_digits:
                    gt_eq = context.get("equation_type")
                    gt_pred_pos = context.get("prediction_positions")
                    if gt_eq is not None and gt_pred_pos is not None:
                        eq_type = int(gt_eq[bi].item())
                        if eq_type >= 0 and eq_type in EQ_INPUT_MAP:
                            enc_map, pos_digits, out_digits = self._run_program(
                                work[bi],
                                context["input_positions"][bi],
                                context["input_abacus"][bi],
                                gt_pred_pos[bi],
                                eq_type,
                            )
                            if out_digits:
                                solver_digits[bi] = out_digits
                                self.last_output_digits[bi] = out_digits

        # 6. Store results in solver_state for the decoder
        if solver_state is not None:
            solver_state["solver_digits"] = solver_digits
            solver_state["eq_pred"] = eq_pred
            solver_state["prediction_positions"] = prediction_positions

        return hidden_states

    def _clear_cache(self):
        self.last_encoder_logits = None
        self.last_gt_encoder_logits = {}
        self.last_output_digits = {}
        self.last_router_logits = None
        self.last_input_role_logits = None
        self.last_output_role_logits = None
        self.last_prediction_positions = None

    def _device(self) -> torch.device:
        return self.digit_classifier[0].weight.device

    # -----------------------------------------------------------------------
    # Loss functions
    # -----------------------------------------------------------------------

    def router_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """CE loss for the equation router.

        Target: equation_type + 1 for physics samples (maps 0–14 → class 1–15),
        class 0 for language samples.
        """
        if self.last_router_logits is None:
            return torch.tensor(0.0, device=self._device())
        # Build targets: physics samples get eq_type+1, language samples get 0
        is_phys = batch["is_physics"]  # (B,) bool
        eq_type = batch["equation_type"]  # (B,) long, -1 for language
        targets = torch.where(
            is_phys,
            eq_type + 1,  # 0–14 → 1–15
            torch.zeros_like(eq_type),  # class 0
        ).clamp(0, NUM_EQ_CLASSES - 1)
        return F.cross_entropy(self.last_router_logits, targets)

    def role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Combined input + output role loss (backward compat wrapper)."""
        return self.input_role_loss(batch) + self.output_role_loss(batch)

    def input_role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-token CE loss for the input role net.

        Target: input_role_labels tensor from the batch.
        Only computed on physics examples.
        """
        if self.last_input_role_logits is None:
            return torch.tensor(0.0, device=self._device())
        role_labels = batch.get("input_role_labels")
        if role_labels is None:
            return torch.tensor(0.0, device=self._device())

        is_phys = batch["is_physics"]
        if not is_phys.any():
            return torch.tensor(0.0, device=self._device())

        logits = self.last_input_role_logits
        B, T, C = logits.shape
        T_label = role_labels.shape[1]
        T_min = min(T, T_label)

        mask = is_phys.unsqueeze(1).expand(B, T_min)
        logits_flat = logits[:, :T_min, :].reshape(-1, C)
        labels_flat = role_labels[:, :T_min].reshape(-1)
        mask_flat = mask.reshape(-1)

        valid = mask_flat & (labels_flat >= 0)
        if not valid.any():
            return torch.tensor(0.0, device=self._device())

        return F.cross_entropy(logits_flat[valid], labels_flat[valid])

    def output_role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-token CE loss for the output role net.

        Target: output_role_labels tensor from the batch.
        Only computed on physics examples.
        """
        if self.last_output_role_logits is None:
            return torch.tensor(0.0, device=self._device())
        role_labels = batch.get("output_role_labels")
        if role_labels is None:
            return torch.tensor(0.0, device=self._device())

        is_phys = batch["is_physics"]
        if not is_phys.any():
            return torch.tensor(0.0, device=self._device())

        logits = self.last_output_role_logits
        B, T, C = logits.shape
        T_label = role_labels.shape[1]
        T_min = min(T, T_label)

        mask = is_phys.unsqueeze(1).expand(B, T_min)
        logits_flat = logits[:, :T_min, :].reshape(-1, C)
        labels_flat = role_labels[:, :T_min].reshape(-1)
        mask_flat = mask.reshape(-1)

        valid = mask_flat & (labels_flat >= 0)
        if not valid.any():
            return torch.tensor(0.0, device=self._device())

        return F.cross_entropy(logits_flat[valid], labels_flat[valid])

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor],
                                  eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Use ground truth encoder logits when available (dual-read), else fall back
        # to the learned-path logits.
        source = self.last_gt_encoder_logits if self.last_gt_encoder_logits else self.last_encoder_logits
        if not source:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0
        for bi, logits_map in source.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for gi in range(MAX_INPUT_GROUPS):
                val = int(batch["input_vals"][bi, gi].item())
                if val < 0:
                    continue
                start = gi * MAX_DIGITS_PER_GROUP
                valid_info = []
                for j in range(MAX_DIGITS_PER_GROUP):
                    p = int(batch["input_positions"][bi, start + j].item())
                    ab = int(batch["input_abacus"][bi, start + j].item())
                    if p >= 0:
                        valid_info.append((p, ab))
                width = len(valid_info)
                if width == 0:
                    continue
                digits = [int(c) for c in f"{val:0{width}d}"]
                for digit, (pos, ab) in zip(digits, valid_info):
                    key = pos * 1000 + ab
                    if key in logits_map:
                        total_loss = total_loss + F.cross_entropy(
                            logits_map[key].unsqueeze(0),
                            torch.tensor([digit], device=self._device()),
                        )
                        count += 1
        return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# SolverDecoder — writes residual into hidden states at layer 11
# ---------------------------------------------------------------------------

class SolverDecoder(nn.Module):
    """Decodes solver output digits into hidden-state residuals.

    Matches the arithmetic decoder pattern: a single linear layer mapping
    one-hot digits to hidden-space vectors, scaled by a learnable parameter.
    No position embedding, no MLP, no hidden-state conditioning.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.decoder = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        solver_state: dict[str, Any],
    ) -> torch.Tensor:
        """Add solver-informed residuals at prediction positions."""
        solver_digits = solver_state.get("solver_digits")
        prediction_positions = solver_state.get("gt_prediction_positions",
                                                 solver_state.get("prediction_positions"))
        if not solver_digits or prediction_positions is None:
            return hidden_states

        B, T, D = hidden_states.shape
        modified = hidden_states
        residual_map: dict[tuple[int, int], torch.Tensor] = {}

        for bi, digits in solver_digits.items():
            for i, digit in enumerate(digits):
                if i >= OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                if pos < 0 or pos >= T:
                    continue
                one_hot = F.one_hot(
                    torch.tensor(digit, device=hidden_states.device), 10
                ).float()
                residual = self.scale * self.decoder(one_hot)
                residual_map[(bi, pos)] = residual
                modified = modified.clone() if not modified.data_ptr() != hidden_states.data_ptr() else modified
                modified[bi, pos] = modified[bi, pos] + residual

        solver_state["decoder_hidden"] = modified
        solver_state["decoder_base_hidden"] = hidden_states
        solver_state["decoder_residuals"] = residual_map
        return modified


# ---------------------------------------------------------------------------
# GPT-2 block wrappers
# ---------------------------------------------------------------------------

class GPT2BlockWithEncoder(nn.Module):
    """Wraps a GPT-2 block at layer 1. Runs the encoder after the block."""

    def __init__(self, block: nn.Module, program: FrozenPhysicsProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None
        self.solver_state: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None, solver_state: dict[str, Any] | None = None) -> None:
        self.context = ctx
        self.solver_state = solver_state

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            self.program(outputs, self.context, self.solver_state)
            return outputs
        self.program(outputs[0], self.context, self.solver_state)
        return outputs


# ===========================================================================
# Scientific Notation (Mantissa+Exponent) Encoder/Decoder for GPT-2
# ===========================================================================


class SciInputRoleNet(nn.Module):
    """Per-token classifier for sci-format input digit roles.

    Roles: 0=not input, 1–76=input digit/sign/exponent position.
    Per group g (0–3), positions within group:
      [0..8]=mantissa digits, [9]=exponent sign, [10..18]=exponent digits.
    Role = 1 + g*19 + position_in_group.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM, eq_embed_dim: int = 32):
        super().__init__()
        self.eq_embed = nn.Embedding(NUM_EQ_CLASSES, eq_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + eq_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, SCI_NUM_INPUT_ROLES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, eq_type: torch.Tensor) -> torch.Tensor:
        B, T, _D = hidden_states.shape
        eq_emb = self.eq_embed(eq_type.clamp(0, NUM_EQ_CLASSES - 1))
        eq_emb_expanded = eq_emb.unsqueeze(1).expand(B, T, -1)
        combined = torch.cat([hidden_states, eq_emb_expanded], dim=-1)
        return self.net(combined)


class SciOutputRoleNet(nn.Module):
    """Per-token classifier for sci-format output digit positions.

    Roles: 0=not output, 1–19=output position.
    [1..9]=mantissa digits, [10]=exponent sign, [11..19]=exponent digits.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM, eq_embed_dim: int = 32):
        super().__init__()
        self.eq_embed = nn.Embedding(NUM_EQ_CLASSES, eq_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + eq_embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, SCI_NUM_OUTPUT_ROLES),
        )
        nn.init.kaiming_normal_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, hidden_states: torch.Tensor, eq_type: torch.Tensor) -> torch.Tensor:
        B, T, _D = hidden_states.shape
        eq_emb = self.eq_embed(eq_type.clamp(0, NUM_EQ_CLASSES - 1))
        eq_emb_expanded = eq_emb.unsqueeze(1).expand(B, T, -1)
        combined = torch.cat([hidden_states, eq_emb_expanded], dim=-1)
        return self.net(combined)


class FrozenPhysicsSciProgram(nn.Module):
    """Learned encoder for mantissa+exponent physics solver.

    Same architecture as FrozenPhysicsProgram but with wider role nets
    and a sci-format solver that outputs (mantissa, exponent) pairs.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(hidden_dim + ABACUS_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.transformer = PhysicsSciProgram()

        self.router = EquationRouter(hidden_dim=hidden_dim)
        self.input_role_net = SciInputRoleNet(hidden_dim=hidden_dim)
        self.output_role_net = SciOutputRoleNet(hidden_dim=hidden_dim)

        # Cached outputs
        self.last_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_gt_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_output_digits: dict[int, list[int]] | None = None
        self.last_router_logits: torch.Tensor | None = None
        self.last_input_role_logits: torch.Tensor | None = None
        self.last_output_role_logits: torch.Tensor | None = None
        self.last_prediction_positions: torch.Tensor | None = None

    def _classify_digit(self, hidden: torch.Tensor, abacus_pos: int) -> torch.Tensor:
        ab_input = torch.tensor([abacus_pos], device=hidden.device, dtype=torch.long)
        ab_emb = self.abacus(ab_input).squeeze(0)
        combined = torch.cat([hidden, ab_emb], dim=-1)
        return self.digit_classifier(combined.unsqueeze(0)).squeeze(0)

    def _read_digits_abacus(
        self,
        hidden_states: torch.Tensor,
        positions: list[int],
        abacus_positions: list[int],
    ) -> tuple[list[int], dict[int, torch.Tensor]]:
        digits = []
        logits_map = {}
        seq_len = hidden_states.size(0)
        for pos, ab_pos in zip(positions, abacus_positions):
            if pos < 0 or pos >= seq_len:
                break
            logits = self._classify_digit(hidden_states[pos].float(), ab_pos)
            digits.append(int(logits.argmax().item()))
            logits_map[pos * 1000 + ab_pos] = logits
        return digits, logits_map

    def _read_sci_number(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
        group_idx: int,
    ) -> tuple[int, int, dict[int, torch.Tensor]]:
        """Read a sci-format number from a single input group.

        Returns (mantissa_value, exponent_value, logits_map).
        """
        base = group_idx * SCI_DIGITS_PER_GROUP
        logits_map: dict[int, torch.Tensor] = {}

        # Read mantissa digits
        m_positions = []
        m_abacus = []
        for mi in range(MAX_MANTISSA_DIGITS):
            p = int(input_positions_flat[base + mi].item())
            a = int(input_abacus_flat[base + mi].item())
            if p >= 0:
                m_positions.append(p)
                m_abacus.append(a)
        if m_positions:
            m_digits, m_logits = self._read_digits_abacus(hidden_states, m_positions, m_abacus)
            logits_map.update(m_logits)
            mantissa = digits_to_number(m_digits)
        else:
            mantissa = 0

        # Read sign (position MAX_MANTISSA_DIGITS in group)
        sign_slot = base + MAX_MANTISSA_DIGITS
        sign_pos = int(input_positions_flat[sign_slot].item())
        is_negative = False
        if sign_pos >= 0:
            # Sign is indicated by the presence of a "-" token at this position.
            # We don't classify it as a digit — the role net detecting it is enough.
            is_negative = True

        # Read exponent digits
        exp_start = base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN
        e_positions = []
        e_abacus = []
        for ei in range(MAX_EXPONENT_DIGITS):
            p = int(input_positions_flat[exp_start + ei].item())
            a = int(input_abacus_flat[exp_start + ei].item())
            if p >= 0:
                e_positions.append(p)
                e_abacus.append(a)
        if e_positions:
            e_digits, e_logits = self._read_digits_abacus(hidden_states, e_positions, e_abacus)
            logits_map.update(e_logits)
            exponent = digits_to_number(e_digits)
        else:
            exponent = 0

        if is_negative:
            exponent = -exponent

        return mantissa, exponent, logits_map

    def _run_sci_program(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
        eq_type: int,
    ) -> tuple[dict[int, torch.Tensor], list[int]]:
        """Extract sci inputs, run solver, return (logits_map, output_digits)."""
        if eq_type not in SCI_EQ_INPUT_MAP:
            return {}, []

        m_names = SCI_EQ_INPUT_MAP[eq_type][0]
        n_inputs = len(m_names)

        all_logits: dict[int, torch.Tensor] = {}
        mantissas = []
        exponents_list = []
        for gi in range(n_inputs):
            m, e, lm = self._read_sci_number(
                hidden_states, input_positions_flat, input_abacus_flat, gi
            )
            all_logits.update(lm)
            mantissas.append(m)
            exponents_list.append(e)

        result_m, result_e = self.transformer.solve(eq_type, mantissas, exponents_list)

        # Encode output as digits: [mantissa_digits..., sign_flag, exponent_digits...]
        m_str = str(abs(result_m)) if result_m != 0 else "0"
        e_str = str(abs(result_e)) if result_e != 0 else "0"

        out_digits = []
        for ch in m_str:
            out_digits.append(int(ch))
        # Sign: encode as 1 for negative, 0 for non-negative
        # The decoder uses this to decide whether to write "-"
        out_digits.append(1 if result_e < 0 else 0)
        for ch in e_str:
            out_digits.append(int(ch))

        return all_logits, out_digits

    def _read_digits_for_supervision(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """Read digits at ground truth positions for supervision loss."""
        logits_map: dict[int, torch.Tensor] = {}
        for gi in range(SCI_MAX_INPUT_GROUPS):
            base = gi * SCI_DIGITS_PER_GROUP
            # Mantissa digits
            for mi in range(MAX_MANTISSA_DIGITS):
                p = int(input_positions_flat[base + mi].item())
                a = int(input_abacus_flat[base + mi].item())
                if p >= 0 and p < hidden_states.size(0):
                    logits = self._classify_digit(hidden_states[p].float(), a)
                    logits_map[p * 1000 + a] = logits
            # Exponent digits
            exp_start = base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN
            for ei in range(MAX_EXPONENT_DIGITS):
                p = int(input_positions_flat[exp_start + ei].item())
                a = int(input_abacus_flat[exp_start + ei].item())
                if p >= 0 and p < hidden_states.size(0):
                    logits = self._classify_digit(hidden_states[p].float(), a)
                    logits_map[p * 1000 + a] = logits
        return logits_map

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: dict[str, Any] | None,
        solver_state: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Run the sci encoder: detect equation, roles, read digits, run solver."""
        if context is None:
            self._clear_cache()
            return hidden_states

        is_phys = context.get("is_physics")
        if is_phys is None or not bool(is_phys.any().item()):
            self._clear_cache()
            return hidden_states

        batch_first = True
        batch_size = int(is_phys.shape[0])
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            batch_first = False
        work = hidden_states if batch_first else hidden_states.transpose(0, 1)

        self.last_encoder_logits = {}
        self.last_gt_encoder_logits = {}
        self.last_output_digits = {}

        attention_mask = context.get("attention_mask")

        # 1. Router
        self.last_router_logits = self.router(work.float(), attention_mask)
        eq_pred = self.last_router_logits.argmax(dim=-1)

        # 2. Sci role nets
        self.last_input_role_logits = self.input_role_net(work.float(), eq_pred)
        self.last_output_role_logits = self.output_role_net(work.float(), eq_pred)
        input_role_pred = self.last_input_role_logits.argmax(dim=-1)
        output_role_pred = self.last_output_role_logits.argmax(dim=-1)

        # 3. Reconstruct positions
        input_positions, prediction_positions = reconstruct_sci_positions(
            input_role_pred, output_role_pred
        )
        eq_type_list = [max(0, int(eq_pred[bi].item()) - 1) for bi in range(batch_size)]
        input_abacus = compute_sci_abacus_from_role(eq_type_list, input_role_pred)

        self.last_prediction_positions = prediction_positions

        # 4. Run solver
        solver_digits: dict[int, list[int]] = {}
        for bi in range(batch_size):
            eq_class = int(eq_pred[bi].item())
            if eq_class == 0:
                continue
            eq_type = eq_class - 1
            if eq_type not in SCI_EQ_INPUT_MAP:
                continue

            logits_map, out_digits = self._run_sci_program(
                work[bi], input_positions[bi], input_abacus[bi], eq_type
            )
            self.last_encoder_logits[bi] = logits_map
            if out_digits:
                self.last_output_digits[bi] = out_digits
                solver_digits[bi] = out_digits

        # 5. Dual-read: ground truth positions for supervision
        if "input_positions" in context:
            active = torch.where(is_phys)[0].tolist()
            for bi in active:
                gt_logits_map = self._read_digits_for_supervision(
                    work[bi], context["input_positions"][bi], context["input_abacus"][bi]
                )
                self.last_gt_encoder_logits[bi] = gt_logits_map

                if bi not in solver_digits:
                    gt_eq = context.get("equation_type")
                    if gt_eq is not None:
                        eq_type = int(gt_eq[bi].item())
                        if eq_type >= 0 and eq_type in SCI_EQ_INPUT_MAP:
                            all_logits, out_digits = self._run_sci_program(
                                work[bi],
                                context["input_positions"][bi],
                                context["input_abacus"][bi],
                                eq_type,
                            )
                            if out_digits:
                                solver_digits[bi] = out_digits
                                self.last_output_digits[bi] = out_digits

        # 6. Store results
        if solver_state is not None:
            solver_state["solver_digits"] = solver_digits
            solver_state["eq_pred"] = eq_pred
            solver_state["prediction_positions"] = prediction_positions

        return hidden_states

    def _clear_cache(self):
        self.last_encoder_logits = None
        self.last_gt_encoder_logits = {}
        self.last_output_digits = {}
        self.last_router_logits = None
        self.last_input_role_logits = None
        self.last_output_role_logits = None
        self.last_prediction_positions = None

    def _device(self) -> torch.device:
        return self.digit_classifier[0].weight.device

    def router_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.last_router_logits is None:
            return torch.tensor(0.0, device=self._device())
        is_phys = batch["is_physics"]
        eq_type = batch["equation_type"]
        targets = torch.where(
            is_phys,
            eq_type + 1,
            torch.zeros_like(eq_type),
        ).clamp(0, NUM_EQ_CLASSES - 1)
        return F.cross_entropy(self.last_router_logits, targets)

    def input_role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.last_input_role_logits is None:
            return torch.tensor(0.0, device=self._device())
        role_labels = batch.get("input_role_labels")
        if role_labels is None:
            return torch.tensor(0.0, device=self._device())
        is_phys = batch["is_physics"]
        if not is_phys.any():
            return torch.tensor(0.0, device=self._device())
        logits = self.last_input_role_logits
        B, T, C = logits.shape
        T_min = min(T, role_labels.shape[1])
        mask = is_phys.unsqueeze(1).expand(B, T_min)
        logits_flat = logits[:, :T_min, :].reshape(-1, C)
        labels_flat = role_labels[:, :T_min].reshape(-1)
        mask_flat = mask.reshape(-1)
        valid = mask_flat & (labels_flat >= 0)
        if not valid.any():
            return torch.tensor(0.0, device=self._device())
        return F.cross_entropy(logits_flat[valid], labels_flat[valid])

    def output_role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.last_output_role_logits is None:
            return torch.tensor(0.0, device=self._device())
        role_labels = batch.get("output_role_labels")
        if role_labels is None:
            return torch.tensor(0.0, device=self._device())
        is_phys = batch["is_physics"]
        if not is_phys.any():
            return torch.tensor(0.0, device=self._device())
        logits = self.last_output_role_logits
        B, T, C = logits.shape
        T_min = min(T, role_labels.shape[1])
        mask = is_phys.unsqueeze(1).expand(B, T_min)
        logits_flat = logits[:, :T_min, :].reshape(-1, C)
        labels_flat = role_labels[:, :T_min].reshape(-1)
        mask_flat = mask.reshape(-1)
        valid = mask_flat & (labels_flat >= 0)
        if not valid.any():
            return torch.tensor(0.0, device=self._device())
        return F.cross_entropy(logits_flat[valid], labels_flat[valid])

    def role_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.input_role_loss(batch) + self.output_role_loss(batch)

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor],
                                  eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        source = self.last_gt_encoder_logits if self.last_gt_encoder_logits else self.last_encoder_logits
        if not source:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0

        for bi, logits_map in source.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for gi in range(SCI_MAX_INPUT_GROUPS):
                base = gi * SCI_DIGITS_PER_GROUP
                # Supervise mantissa digits
                val = int(batch["input_vals"][bi, gi].item()) if gi < batch["input_vals"].shape[1] else -1
                if val < 0:
                    continue
                m_str = str(val)
                for di, ch in enumerate(m_str):
                    p = int(batch["input_positions"][bi, base + di].item())
                    ab = int(batch["input_abacus"][bi, base + di].item())
                    if p >= 0:
                        key = p * 1000 + ab
                        if key in logits_map:
                            total_loss = total_loss + F.cross_entropy(
                                logits_map[key].unsqueeze(0),
                                torch.tensor([int(ch)], device=self._device()),
                            )
                            count += 1

                # Supervise exponent digits
                if "input_exponents" not in batch:
                    continue
                exp_val = int(batch["input_exponents"][bi, gi].item())
                e_str = str(abs(exp_val)) if exp_val != 0 else "0"
                exp_start = base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN
                for di, ch in enumerate(e_str):
                    p = int(batch["input_positions"][bi, exp_start + di].item())
                    ab = int(batch["input_abacus"][bi, exp_start + di].item())
                    if p >= 0:
                        key = p * 1000 + ab
                        if key in logits_map:
                            total_loss = total_loss + F.cross_entropy(
                                logits_map[key].unsqueeze(0),
                                torch.tensor([int(ch)], device=self._device()),
                            )
                            count += 1

        return total_loss / max(count, 1)


class SolverSciDecoder(nn.Module):
    """Decodes sci solver output into hidden-state residuals.

    Same architecture as SolverDecoder but handles the wider sci output format
    (mantissa digits + sign flag + exponent digits).
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        # Digit decoder (0-9 for mantissa/exponent digits)
        self.decoder = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
        # Sign decoder (0=positive, 1=negative for exponent sign)
        self.sign_decoder = nn.Linear(2, hidden_dim, bias=False)
        nn.init.normal_(self.sign_decoder.weight, mean=0.0, std=0.02)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        hidden_states: torch.Tensor,
        solver_state: dict[str, Any],
    ) -> torch.Tensor:
        solver_digits = solver_state.get("solver_digits")
        prediction_positions = solver_state.get("gt_prediction_positions",
                                                 solver_state.get("prediction_positions"))
        if not solver_digits or prediction_positions is None:
            return hidden_states

        B, T, D = hidden_states.shape
        modified = hidden_states
        residual_map: dict[tuple[int, int], torch.Tensor] = {}

        for bi, digits in solver_digits.items():
            for i, digit in enumerate(digits):
                if i >= SCI_OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                if pos < 0 or pos >= T:
                    continue

                # Determine if this is a sign position or a digit position
                # In the output digits list from the encoder:
                # [mantissa_digits..., sign_flag, exponent_digits...]
                # We need to know where the sign is. The encoder writes digits
                # in sequence: m_len mantissa digits, 1 sign, e_len exponent digits.
                # The sign flag is 0 or 1 (not 0-9), so use sign_decoder.
                if digit in (0, 1) and self._is_sign_position(digits, i):
                    one_hot = F.one_hot(
                        torch.tensor(digit, device=hidden_states.device), 2
                    ).float()
                    residual = self.scale * self.sign_decoder(one_hot)
                else:
                    one_hot = F.one_hot(
                        torch.tensor(min(digit, 9), device=hidden_states.device), 10
                    ).float()
                    residual = self.scale * self.decoder(one_hot)

                residual_map[(bi, pos)] = residual
                if modified.data_ptr() == hidden_states.data_ptr():
                    modified = modified.clone()
                modified[bi, pos] = modified[bi, pos] + residual

        solver_state["decoder_hidden"] = modified
        solver_state["decoder_base_hidden"] = hidden_states
        solver_state["decoder_residuals"] = residual_map
        return modified

    @staticmethod
    def _is_sign_position(digits: list[int], idx: int) -> bool:
        """Heuristic: the sign position is after all mantissa digits and before exponent digits.

        In the output list: [m_digit, m_digit, ..., sign_flag, e_digit, e_digit, ...]
        The sign flag is the only value that's 0 or 1 and is not at the start (mantissa
        digits can also be 0 or 1). We identify it by finding the transition point.

        Since mantissa has no leading zeros and is at least 1 digit, and the sign is
        always present, we can find it.
        """
        # The sign is always present in the output list. For a mantissa of N digits,
        # the sign is at index N.
        # Count consecutive digits that could be mantissa (first non-zero then any digit)
        if idx == 0:
            return False  # First position is always mantissa
        # Check if preceding digits form a valid mantissa (no leading zeros except for 0 itself)
        # and following digits form valid exponent digits
        # Simple heuristic: sign is the element just before the exponent digits start
        # Since we don't have the exact split, check if there are digits after this position
        # that could be exponent digits
        remaining = digits[idx + 1:]
        if not remaining:
            return False
        # If this position has value 0 or 1, and all remaining values are 0-9, it could be sign
        if digits[idx] not in (0, 1):
            return False
        return True


class GPT2BlockWithSciEncoder(nn.Module):
    """Wraps a GPT-2 block at layer 1. Runs the sci encoder after the block."""

    def __init__(self, block: nn.Module, program: FrozenPhysicsSciProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None
        self.solver_state: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None, solver_state: dict[str, Any] | None = None) -> None:
        self.context = ctx
        self.solver_state = solver_state

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            self.program(outputs, self.context, self.solver_state)
            return outputs
        self.program(outputs[0], self.context, self.solver_state)
        return outputs


