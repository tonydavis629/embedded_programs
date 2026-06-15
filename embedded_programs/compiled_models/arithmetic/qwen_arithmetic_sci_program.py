"""
Two-layer arithmetic_sci program for Qwen: encoder at early layer, post-norm decoder.

Combines the ExpressionDetector pattern from arithmetic with the sci number
reading pattern from physics_sci. The encoder reads mantissa+exponent operands
and runs the compiled NumericalProgram solver. The decoder uses cross-attention
to inject mantissa+sign+exponent digits into logit space after RMSNorm.

Both modules communicate through ArithmeticSciProgramState.
"""
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Num,
    Expr,
    collect_leaves,
)
from embedded_programs.compiled_models.arithmetic.arithmetic_sci import (
    SCI_MAX_OPERANDS,
    SCI_MAX_OPS,
    SCI_ARITH_OUT_WIDTH,
    SCI_INPUT_POS_SIZE,
    SCI_DIGITS_PER_GROUP,
    compile_and_run_sci,
)
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    _ops_to_ast,
    digits_to_number,
    number_to_digits,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ExpressionDetector,
    ResultPositionPredictor,
    expression_detector_loss,
    result_predictor_loss,
    extract_result_positions,
)
from embedded_programs.compiled_models.physics.physics import (
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    EXPONENT_SIGN,
    EXPONENT_ABACUS_OFFSET,
    SCI_OUT_WIDTH,
)
from embedded_programs.constants import QWEN_DIM
from embedded_programs.embeddings.abacus import AbacusEmbedding, ABACUS_DIM


@dataclass
class ArithmeticSciProgramState:
    """Shared state between encoder and decoder."""
    encoder_logits: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    decoder_digits: dict[int, dict[int, int]] = field(default_factory=dict)
    output_digits: dict[int, list[int]] = field(default_factory=dict)
    min_confidence: dict[int, float] = field(default_factory=dict)
    early_hidden_states: torch.Tensor | None = None
    late_hidden_states: torch.Tensor | None = None
    classifier_hidden_states: torch.Tensor | None = None
    expression_ops: dict[int, torch.Tensor] = field(default_factory=dict)
    n_operands: dict[int, int] = field(default_factory=dict)
    n_ops: dict[int, int] = field(default_factory=dict)

    def clear(self) -> None:
        self.encoder_logits.clear()
        self.decoder_digits.clear()
        self.output_digits.clear()
        self.min_confidence.clear()
        self.early_hidden_states = None
        self.late_hidden_states = None
        self.classifier_hidden_states = None
        self.expression_ops.clear()
        self.n_operands.clear()
        self.n_ops.clear()


class QwenArithmeticSciEncoder(nn.Module):
    """Early-layer encoder for sci-notation arithmetic.

    Reads mantissa+exponent operands from hidden states using the same
    _read_sci_number pattern as FrozenPhysicsSciProgram, then runs the
    compiled ArithmeticSci solver.
    """

    def __init__(self, state: ArithmeticSciProgramState, hidden_dim: int = QWEN_DIM):
        super().__init__()
        self.state = state
        self.detector_prob: float = 0.0

        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(hidden_dim + ABACUS_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.expression_detector = ExpressionDetector(hidden_dim)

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
    ) -> tuple[list[int], dict[int, torch.Tensor], list[float]]:
        digits = []
        logits_map = {}
        confidences = []
        seq_len = hidden_states.size(0)
        for pos, ab_pos in zip(positions, abacus_positions):
            if pos < 0 or pos >= seq_len:
                break
            logits = self._classify_digit(hidden_states[pos].float(), ab_pos)
            digits.append(int(logits.argmax().item()))
            logits_map[pos * 1000 + ab_pos] = logits
            confidences.append(F.softmax(logits, dim=-1).max().item())
        return digits, logits_map, confidences

    def _read_sci_number(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
        group_idx: int,
    ) -> tuple[int, int, dict[int, torch.Tensor], list[float]]:
        """Read a sci-format number from a single input group."""
        base = group_idx * SCI_DIGITS_PER_GROUP
        logits_map: dict[int, torch.Tensor] = {}
        all_confidences: list[float] = []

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
            m_digits, m_logits, m_confs = self._read_digits_abacus(
                hidden_states, m_positions, m_abacus
            )
            logits_map.update(m_logits)
            all_confidences.extend(m_confs)
            mantissa = digits_to_number(m_digits)
        else:
            mantissa = 0

        # Read sign (position MAX_MANTISSA_DIGITS in group)
        sign_slot = base + MAX_MANTISSA_DIGITS
        sign_pos = int(input_positions_flat[sign_slot].item())
        is_negative = sign_pos >= 0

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
            e_digits, e_logits, e_confs = self._read_digits_abacus(
                hidden_states, e_positions, e_abacus
            )
            logits_map.update(e_logits)
            all_confidences.extend(e_confs)
            exponent = digits_to_number(e_digits)
        else:
            exponent = 0

        if is_negative:
            exponent = -exponent

        return mantissa, exponent, logits_map, all_confidences

    def _run_program_sci(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat: torch.Tensor,
        input_abacus_flat: torch.Tensor,
        prediction_positions: torch.Tensor,
        expression_ops: torch.Tensor,
        n_operands: int,
        n_ops: int,
    ):
        """Extract sci inputs, reconstruct AST, run solver, return results."""
        encoder_logits_map: dict[int, torch.Tensor] = {}
        all_confidences: list[float] = []

        mantissas = []
        exponents_list = []
        input_vals = []
        for oi in range(n_operands):
            m, e, lm, confs = self._read_sci_number(
                hidden_states, input_positions_flat, input_abacus_flat, oi
            )
            encoder_logits_map.update(lm)
            all_confidences.extend(confs)
            mantissas.append(m)
            exponents_list.append(e)
            input_vals.append(m)

        min_conf = min(all_confidences) if all_confidences else 0.0

        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]
        if not p_pos:
            return encoder_logits_map, {}, [], min_conf

        # Reconstruct AST from expression_ops
        ops_list = []
        for oi in range(n_ops):
            op = (
                int(expression_ops[oi, 0].item()),
                int(expression_ops[oi, 1].item()),
                int(expression_ops[oi, 2].item()),
                int(expression_ops[oi, 3].item()),
            )
            if op[0] == OP_NOP:
                break
            ops_list.append(op)

        ast, _ = _ops_to_ast(ops_list, input_vals, n_operands, len(ops_list))

        # Run compiled solver
        try:
            result_m, result_e = compile_and_run_sci(ast, mantissas, exponents_list)
        except Exception:
            return encoder_logits_map, {}, [], min_conf

        result_m = max(0, result_m)
        result_m = min(result_m, 10**MAX_MANTISSA_DIGITS - 1)

        # Encode output as digits: [mantissa_digits..., sign_flag, exponent_digits...]
        m_str = str(abs(result_m)) if result_m != 0 else "0"
        e_str = str(abs(result_e)) if result_e != 0 else "0"

        out_digits = []
        for ch in m_str:
            out_digits.append(int(ch))
        out_digits.append(1 if result_e < 0 else 0)
        for ch in e_str:
            out_digits.append(int(ch))

        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p < hidden_states.size(0)]
        for digit, pos in zip(out_digits[:len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, out_digits, min_conf

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        if context is None:
            self.state.encoder_logits.clear()
            self.state.early_hidden_states = None
            return hidden_states

        is_arith = context.get("is_arithmetic_sci")
        if is_arith is None or not bool(is_arith.any().item()):
            self.state.encoder_logits.clear()
            self.state.early_hidden_states = None
            return hidden_states

        batch_size = int(is_arith.shape[0])
        work = hidden_states
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)

        self.state.early_hidden_states = work.detach()
        self.state.encoder_logits.clear()

        active = torch.where(is_arith)[0].tolist()
        for bi in active:
            use_detector = (not self.training) or (torch.rand(1).item() < self.detector_prob)

            if not use_detector:
                ctx_input_positions = context["input_positions"][bi]
                ctx_input_abacus = context["input_abacus"][bi]
                ctx_pred_positions = context["prediction_positions"][bi]
                ctx_expression_ops = context["expression_ops"][bi]
                ctx_n_operands = int(context["num_operands"][bi].item())
                ctx_n_ops = int(context["num_ops"][bi].item())
            else:
                # Use expression detector for input parsing
                sample_hidden = work[bi:bi+1].detach()
                from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
                    extract_input_from_detector,
                )
                role_logits, place_logits, op_logits = self.expression_detector(sample_hidden)
                det_ctx = extract_input_from_detector(
                    role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                )

                # Try op_classifier_hook for word problems
                hook = getattr(self, '_op_classifier_hook', None)
                should_use_hook = False
                if hook is not None and det_ctx is not None:
                    from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_OPERATOR
                    if det_ctx["num_ops"] == 0:
                        should_use_hook = True
                    else:
                        op_mask = role_logits.squeeze(0).argmax(-1) == ROLE_OPERATOR
                        if op_mask.any():
                            op_conf = role_logits.squeeze(0).softmax(-1)[op_mask, ROLE_OPERATOR].min().item()
                            should_use_hook = op_conf < 0.8
                        else:
                            should_use_hook = True
                elif hook is not None and det_ctx is None:
                    should_use_hook = False
                if hook is not None and should_use_hook:
                    from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_DIGIT
                    pred_roles = role_logits.squeeze(0).argmax(-1)
                    n_digit_groups = 0
                    in_group = False
                    for t in range(pred_roles.size(0)):
                        if pred_roles[t] == ROLE_DIGIT:
                            if not in_group:
                                n_digit_groups += 1
                                in_group = True
                        else:
                            in_group = False
                    n_ops_needed = max(1, n_digit_groups - 1)
                    op_pred = hook(sample_hidden, role_logits, bi=bi, n_ops_needed=n_ops_needed)
                    det_ctx = extract_input_from_detector(
                        role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                        op_override=op_pred,
                    )

                if det_ctx is None:
                    if self.training:
                        use_detector = False
                        ctx_input_positions = context["input_positions"][bi]
                        ctx_input_abacus = context["input_abacus"][bi]
                        ctx_pred_positions = context["prediction_positions"][bi]
                        ctx_expression_ops = context["expression_ops"][bi]
                        ctx_n_operands = int(context["num_operands"][bi].item())
                        ctx_n_ops = int(context["num_ops"][bi].item())
                    else:
                        continue
                else:
                    dev = work.device
                    # Detector returns integer-arithmetic format (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND).
                    # Remap to sci layout: each operand's digits go into mantissa slots
                    # of the SCI_DIGITS_PER_GROUP layout (exponent/sign slots stay -1).
                    from embedded_programs.data.arithmetic import MAX_OPERANDS, MAX_DIGITS_PER_OPERAND
                    det_positions = det_ctx["input_positions"]
                    det_abacus = det_ctx["input_abacus"]
                    sci_positions = [-1] * SCI_INPUT_POS_SIZE
                    sci_abacus = [0] * SCI_INPUT_POS_SIZE
                    det_n = det_ctx["num_operands"]
                    for oi in range(min(det_n, SCI_MAX_OPERANDS)):
                        det_base = oi * MAX_DIGITS_PER_OPERAND
                        sci_base = oi * SCI_DIGITS_PER_GROUP
                        for di in range(MAX_DIGITS_PER_OPERAND):
                            if det_base + di < len(det_positions):
                                sci_positions[sci_base + di] = det_positions[det_base + di]
                                sci_abacus[sci_base + di] = det_abacus[det_base + di]
                    ctx_input_positions = torch.tensor(sci_positions, dtype=torch.long, device=dev)
                    ctx_input_abacus = torch.tensor(sci_abacus, dtype=torch.long, device=dev)
                    ctx_expression_ops = torch.tensor(det_ctx["expression_ops"], dtype=torch.long, device=dev)
                    ctx_n_operands = det_ctx["num_operands"]
                    ctx_n_ops = det_ctx["num_ops"]
                    self.state.expression_ops[bi] = ctx_expression_ops
                    self.state.n_operands[bi] = ctx_n_operands
                    self.state.n_ops[bi] = ctx_n_ops
                    ctx_pred_positions = torch.arange(SCI_OUT_WIDTH, dtype=torch.long, device=dev)

            if ctx_n_operands == 0 or ctx_n_ops == 0:
                continue

            encoder_logits_map, position_digits, out_digits, min_conf = self._run_program_sci(
                work[bi],
                ctx_input_positions,
                ctx_input_abacus,
                ctx_pred_positions,
                ctx_expression_ops,
                ctx_n_operands,
                ctx_n_ops,
            )
            self.state.encoder_logits[bi] = encoder_logits_map
            self.state.decoder_digits[bi] = position_digits
            self.state.output_digits[bi] = out_digits
            self.state.min_confidence[bi] = min_conf

        return hidden_states

    def _device(self) -> torch.device:
        return self.digit_classifier[0].weight.device

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss for digit reading (mantissa + exponent digits)."""
        if not self.state.encoder_logits:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0

        for bi, logits_map in self.state.encoder_logits.items():
            n_operands = int(batch["num_operands"][bi].item())
            for oi in range(n_operands):
                val = int(batch["input_vals"][bi, oi].item())
                if val < 0:
                    continue

                base = oi * SCI_DIGITS_PER_GROUP

                # Mantissa digits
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

                # Exponent digits
                if "input_exponents" not in batch:
                    continue
                exp_val = int(batch["input_exponents"][bi, oi].item())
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

    def detector_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Expression detector loss adapted for sci format.

        The expression detector was designed for integer arithmetic (3 digits
        per operand). We build adapted input_positions/input_abacus that only
        contain mantissa digit positions (first MAX_MANTISSA_DIGITS per group)
        remapped to the detector's 3-digit-per-operand layout.
        """
        if self.state.early_hidden_states is None:
            return torch.tensor(0.0, device=self._device())

        from embedded_programs.data.arithmetic import MAX_OPERANDS, MAX_DIGITS_PER_OPERAND

        device = self.state.early_hidden_states.device
        is_arith = batch.get("is_arithmetic_sci", batch.get("is_general_arithmetic"))
        if is_arith is None or not is_arith.any():
            return torch.tensor(0.0, device=device)

        B = is_arith.shape[0]
        # Build adapted positions: only mantissa digits, mapped to 3-digit layout
        adapted_pos = torch.full((B, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), -1,
                                  dtype=torch.long, device=device)
        adapted_ab = torch.zeros((B, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
                                  dtype=torch.long, device=device)

        orig_pos = batch["input_positions"]
        orig_ab = batch["input_abacus"]

        for bi in range(B):
            if not is_arith[bi]:
                continue
            n_op = min(int(batch["num_operands"][bi].item()), MAX_OPERANDS)
            for oi in range(n_op):
                sci_base = oi * SCI_DIGITS_PER_GROUP
                det_base = oi * MAX_DIGITS_PER_OPERAND
                # Copy up to MAX_DIGITS_PER_OPERAND mantissa positions
                for di in range(min(MAX_DIGITS_PER_OPERAND, MAX_MANTISSA_DIGITS)):
                    if sci_base + di < orig_pos.shape[1]:
                        adapted_pos[bi, det_base + di] = orig_pos[bi, sci_base + di]
                        adapted_ab[bi, det_base + di] = orig_ab[bi, sci_base + di]

        adapted = {
            "is_general_arithmetic": is_arith,
            "input_positions": adapted_pos,
            "input_abacus": adapted_ab,
            "num_operands": batch["num_operands"],
            "operator_positions": batch["operator_positions"],
            "operator_types": batch["operator_types"],
        }
        return expression_detector_loss(
            self.expression_detector, self.state.early_hidden_states, adapted
        )


class QwenArithmeticSciDecoder(nn.Module):
    """Cross-attention decoder with post-norm logit-space injection for sci arithmetic.

    Same pattern as QwenArithmeticDecoder but handles sci output format
    (mantissa digits + sign flag + exponent digits).
    """

    def __init__(self, state: ArithmeticSciProgramState, hidden_dim: int = QWEN_DIM):
        super().__init__()
        self.state = state
        key_dim = 64

        self.digit_slot_keys = nn.Parameter(torch.randn(SCI_OUT_WIDTH, key_dim) * 0.02)
        self.digit_value_proj = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.digit_value_proj.weight, mean=0.0, std=0.02)
        self.sign_value_proj = nn.Linear(2, hidden_dim, bias=False)
        nn.init.normal_(self.sign_value_proj.weight, mean=0.0, std=0.02)
        self.query_proj = nn.Linear(hidden_dim, key_dim, bias=False)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.detector_prob: float = 0.0

        self.result_predictor = ResultPositionPredictor(hidden_dim)

    def _is_sign_position(self, digits: list[int], idx: int) -> bool:
        """Heuristic: sign position is after mantissa digits and before exponent digits."""
        if idx == 0:
            return False
        if digits[idx] not in (0, 1):
            return False
        remaining = digits[idx + 1:]
        if not remaining:
            return False
        return True

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        """Capture hidden states; return UNCHANGED. Injection happens post-norm."""
        if context is None:
            self.state.late_hidden_states = None
            return hidden_states

        is_arith = context.get("is_arithmetic_sci")
        if is_arith is None or not bool(is_arith.any().item()):
            self.state.late_hidden_states = None
            return hidden_states

        batch_size = int(is_arith.shape[0])
        work = hidden_states
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)

        self.state.late_hidden_states = work.detach()

        active = torch.where(is_arith)[0].tolist()
        for bi in active:
            if bi not in self.state.output_digits or not self.state.output_digits[bi]:
                continue

            out_digits = self.state.output_digits[bi]
            position_digits = self.state.decoder_digits.get(bi, {})

            use_detector = (not self.training) or (torch.rand(1).item() < self.detector_prob)

            if use_detector:
                sample_hidden = work[bi:bi+1].detach()
                result_logits, result_place_logits = self.result_predictor(sample_hidden)
                res_ctx = extract_result_positions(
                    result_logits.squeeze(0), result_place_logits.squeeze(0),
                )
                if res_ctx is not None:
                    pred_positions = res_ctx["prediction_positions"]
                    position_digits = {}
                    visible = [p for p in pred_positions if 0 <= p < work.size(1)]
                    for digit, pos in zip(out_digits[:len(visible)], visible):
                        position_digits[pos] = digit
                    self.state.decoder_digits[bi] = position_digits

        return hidden_states

    def compute_logit_injection(
        self, lm_head_weight: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute logit-space injection from detached hidden states."""
        device = self._device()
        base_hidden = self.state.late_hidden_states
        if base_hidden is None or not self.state.decoder_digits or not self.state.output_digits:
            return None

        with torch.autocast("cuda", enabled=False):
            base_hidden = base_hidden.float()
            lm_w = lm_head_weight.float()
            hidden_dim = base_hidden.shape[-1]

            injection_list: list[torch.Tensor] = []
            coords: list[tuple[int, int]] = []

            for bi, position_digits in self.state.decoder_digits.items():
                if not position_digits:
                    continue
                out_digits = self.state.output_digits.get(bi, [])
                if not out_digits:
                    continue

                # Build digit values: handle sign positions differently
                digit_values = []
                for i, d in enumerate(out_digits[:SCI_OUT_WIDTH]):
                    if self._is_sign_position(out_digits, i):
                        oh = F.one_hot(torch.tensor(d, device=device), 2).float()
                        digit_values.append(self.sign_value_proj(oh))
                    else:
                        oh = F.one_hot(torch.tensor(min(d, 9), device=device), 10).float()
                        digit_values.append(self.digit_value_proj(oh))
                while len(digit_values) < SCI_OUT_WIDTH:
                    digit_values.append(torch.zeros(hidden_dim, device=device))
                digit_values_t = torch.stack(digit_values)

                for pos in position_digits:
                    if pos < 0 or pos >= base_hidden.shape[1]:
                        continue
                    h = base_hidden[bi, pos]
                    query = self.query_proj(h)
                    attn_logits = query @ self.digit_slot_keys.float().T
                    attn_weights = F.softmax(attn_logits, dim=-1)
                    injection = self.logit_scale * (attn_weights @ digit_values_t)
                    injection_list.append(injection)
                    coords.append((bi, pos))

            if not injection_list:
                return None

            inj_stack = torch.stack(injection_list)
            logit_deltas = inj_stack @ lm_w.T

            self._injection_coords = coords
            return logit_deltas

    def decoder_residual_loss(
        self,
        ln_f: nn.Module,
        lm_head_weight: torch.Tensor,
        digit_token_ids: list[int],
    ) -> torch.Tensor:
        """Cross-attention injection projected through digit rows of lm_head."""
        device = self._device()
        base_hidden = self.state.late_hidden_states
        if base_hidden is None or not self.state.decoder_digits or not self.state.output_digits:
            return torch.tensor(0.0, device=device)

        with torch.autocast("cuda", enabled=False):
            base_hidden = base_hidden.float()
            digit_ids_tensor = torch.tensor(digit_token_ids, device=device)
            digit_w = lm_head_weight[digit_ids_tensor].float()
            hidden_dim = base_hidden.shape[-1]

            injection_list: list[torch.Tensor] = []
            targets: list[int] = []

            for bi, position_digits in self.state.decoder_digits.items():
                if not position_digits:
                    continue
                out_digits = self.state.output_digits.get(bi, [])
                if not out_digits:
                    continue

                digit_values = []
                for i, d in enumerate(out_digits[:SCI_OUT_WIDTH]):
                    if self._is_sign_position(out_digits, i):
                        oh = F.one_hot(torch.tensor(d, device=device), 2).float()
                        digit_values.append(self.sign_value_proj(oh))
                    else:
                        oh = F.one_hot(torch.tensor(min(d, 9), device=device), 10).float()
                        digit_values.append(self.digit_value_proj(oh))
                while len(digit_values) < SCI_OUT_WIDTH:
                    digit_values.append(torch.zeros(hidden_dim, device=device))
                digit_values_t = torch.stack(digit_values)

                for pos, digit in position_digits.items():
                    if pos < 0 or pos >= base_hidden.shape[1]:
                        continue
                    # Skip sign positions for digit-based loss
                    h_base = base_hidden[bi, pos]
                    query = self.query_proj(h_base)
                    attn_logits = query @ self.digit_slot_keys.float().T
                    attn_weights = F.softmax(attn_logits, dim=-1)
                    injection = self.logit_scale * (attn_weights @ digit_values_t)
                    injection_list.append(injection)
                    targets.append(min(digit, 9))

            if not injection_list:
                return torch.tensor(0.0, device=device)

            inj_stack = torch.stack(injection_list)
            logits = inj_stack @ digit_w.T
            target_tensor = torch.tensor(targets, device=device)
            return F.cross_entropy(logits, target_tensor)

    def decoder_supervision_loss(
        self, lm_head_weight: torch.Tensor, digit_token_ids: list[int]
    ) -> torch.Tensor:
        """Direct decoder supervision: project one-hot digits through full lm_head."""
        device = self._device()
        if not self.state.output_digits:
            return torch.tensor(0.0, device=device)

        with torch.autocast("cuda", enabled=False):
            lm_w = lm_head_weight.detach().float()
            logits_list: list[torch.Tensor] = []
            targets: list[int] = []

            for bi, out_digits in self.state.output_digits.items():
                for i, digit in enumerate(out_digits[:SCI_OUT_WIDTH]):
                    if self._is_sign_position(out_digits, i):
                        continue  # skip sign positions
                    one_hot = F.one_hot(torch.tensor(min(digit, 9), device=device), 10).float()
                    dec_out = self.logit_scale * self.digit_value_proj(one_hot)
                    vocab_logits = dec_out @ lm_w.T
                    logits_list.append(vocab_logits)
                    targets.append(digit_token_ids[min(digit, 9)])

            if not logits_list:
                return torch.tensor(0.0, device=device)

            return F.cross_entropy(
                torch.stack(logits_list),
                torch.tensor(targets, device=device),
            )

    def result_pred_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.state.late_hidden_states is None:
            return torch.tensor(0.0, device=self._device())
        adapted = dict(batch)
        if "is_general_arithmetic" not in adapted and "is_arithmetic_sci" in adapted:
            adapted["is_general_arithmetic"] = adapted["is_arithmetic_sci"]
        return result_predictor_loss(self.result_predictor, self.state.late_hidden_states, adapted)

    def _device(self) -> torch.device:
        return self.digit_value_proj.weight.device


# -- Block wrappers --

class QwenBlockWithArithmeticSciEncoder(nn.Module):
    def __init__(self, block: nn.Module, encoder: QwenArithmeticSciEncoder):
        super().__init__()
        self.block = block
        self.program = encoder
        self.context: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        hidden = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
        hidden = self.program(hidden, self.context)
        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])


class QwenBlockWithArithmeticSciDecoder(nn.Module):
    def __init__(self, block: nn.Module, decoder_module: QwenArithmeticSciDecoder):
        super().__init__()
        self.block = block
        self.program = decoder_module
        self.context: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        hidden = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
        hidden = self.program(hidden, self.context)
        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])
