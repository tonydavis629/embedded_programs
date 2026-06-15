"""
Two-layer arithmetic program: ArithmeticEncoder (early layer) + ArithmeticDecoder (late layer).

ArithmeticEncoder sits at an early transformer layer to read operand digits and
run the symbolic engine using strong lexical/token identity signals.
ArithmeticDecoder sits at a late layer to inject result digits into hidden states
using the semantic "about to produce the answer" signal.

Both modules communicate through a shared ArithmeticProgramState dataclass.
"""
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    ArithmeticExpressionCompiler,
    BinOp,
    Num,
    Expr,
    collect_leaves,
    compile_and_run,
)
from embedded_programs.compilers.numerical import NumericalProgram
from embedded_programs.constants import GPT2_DIM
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
)
from embedded_programs.embeddings.abacus import AbacusEmbedding, ABACUS_DIM
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ExpressionDetector,
    ResultPositionPredictor,
    ROLE_DIGIT,
    expression_detector_loss,
    result_predictor_loss,
    extract_input_from_detector,
    extract_result_positions,
    extract_from_detector,
)


def digits_to_number(digits: list[int]) -> int:
    n = 0
    for d in digits:
        n = n * 10 + d
    return n


def number_to_digits(n: int, width: int) -> list[int]:
    s = f"{n:0{width}d}"
    return [int(c) for c in s[-width:]]


def _ops_to_ast(
    ops: list[tuple[int, int, int, int]],
    input_vals: list[int],
    n_operands: int,
    n_ops: int,
) -> tuple[Expr, int]:
    nodes: dict[int, Expr] = {}
    for i in range(n_operands):
        nodes[i] = Num(input_vals[i])

    op_map = {OP_ADD: '+', OP_SUB: '-', OP_MUL: '*', OP_DIV: '/'}

    for oi in range(n_ops):
        op_code, left_idx, right_idx, target_idx = ops[oi]
        if op_code == OP_NOP:
            break
        left = nodes[left_idx]
        right = nodes[right_idx]
        nodes[target_idx] = BinOp(op_map[op_code], left, right)

    result_idx = max(nodes.keys())
    return nodes[result_idx], result_idx


@dataclass
class ArithmeticProgramState:
    """Shared state between ArithmeticEncoder and ArithmeticDecoder."""
    encoder_logits: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    decoder_digits: dict[int, dict[int, int]] = field(default_factory=dict)
    output_digits: dict[int, list[int]] = field(default_factory=dict)
    min_confidence: dict[int, float] = field(default_factory=dict)
    early_hidden_states: torch.Tensor | None = None
    late_hidden_states: torch.Tensor | None = None
    classifier_hidden_states: torch.Tensor | None = None
    # Per-sample expression ops/operand counts for decoder to use at inference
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


class ArithmeticEncoder(nn.Module):
    """Early-layer encoder: detects expression structure and reads operand digits.

    Runs at an early transformer layer where hidden states carry strong lexical
    signal. Classifies digits, runs the symbolic engine, and stores results in
    shared state. Returns hidden states UNCHANGED.
    """

    def __init__(self, state: ArithmeticProgramState):
        super().__init__()
        self.state = state
        self.detector_prob: float = 0.0  # anneal from 0 (all GT) to 1 (all detector)
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(GPT2_DIM + ABACUS_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.expression_detector = ExpressionDetector(GPT2_DIM)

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

    def _run_program(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat,
        input_abacus_flat,
        prediction_positions,
        expression_ops,
        n_operands: int,
        n_ops: int,
    ):
        encoder_logits_map: dict[int, torch.Tensor] = {}
        all_confidences: list[float] = []

        input_vals = []
        for oi in range(n_operands):
            start = oi * MAX_DIGITS_PER_OPERAND
            positions = [
                int(input_positions_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_OPERAND)
            ]
            abacus_pos = [
                int(input_abacus_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_OPERAND)
            ]
            valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
            if valid_pos:
                valid_p = [v[0] for v in valid_pos]
                valid_a = [v[1] for v in valid_pos]
                digits, lm, confs = self._read_digits_abacus(hidden_states, valid_p, valid_a)
                encoder_logits_map.update(lm)
                all_confidences.extend(confs)
                input_vals.append(digits_to_number(digits))
            else:
                input_vals.append(0)

        min_conf = min(all_confidences) if all_confidences else 0.0

        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]
        if not p_pos:
            return encoder_logits_map, {}, [], min_conf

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

        result = compile_and_run(ast)
        result = max(0, result)
        result = min(result, 10**OUT_WIDTH - 1)

        out_digits = number_to_digits(result, OUT_WIDTH)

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

        is_arith = context.get("is_general_arithmetic")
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

        # Cache for detector loss computation
        self.state.early_hidden_states = work.detach()
        self.state.encoder_logits.clear()

        active = torch.where(is_arith)[0].tolist()
        for bi in active:
            use_detector = (not self.training) or (torch.rand(1).item() < self.detector_prob)

            if use_detector:
                sample_hidden = work[bi:bi+1].detach()
                role_logits, place_logits, op_logits = self.expression_detector(sample_hidden)
                det_ctx = extract_input_from_detector(
                    role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                )
                # Try op_classifier_hook when detector finds no operators
                # or when detected operators have low confidence (false positives)
                hook = getattr(self, '_op_classifier_hook', None)
                should_use_hook = False
                if hook is not None and det_ctx is not None:
                    if det_ctx["num_ops"] == 0:
                        should_use_hook = True
                    else:
                        # Check operator confidence from role_logits
                        from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_OPERATOR
                        op_mask = role_logits.squeeze(0).argmax(-1) == ROLE_OPERATOR
                        if op_mask.any():
                            op_conf = role_logits.squeeze(0).softmax(-1)[op_mask, ROLE_OPERATOR].min().item()
                            should_use_hook = op_conf < 0.8  # false positives ~0.5, real ops ~1.0
                        else:
                            should_use_hook = True
                elif hook is not None and det_ctx is None:
                    should_use_hook = False
                if hook is not None and should_use_hook:
                    # Count digit groups from role detector (not det_ctx which
                    # truncates to operator count).  Word problems have no
                    # operator tokens so det_ctx["num_operands"] is always 1.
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
                    # Detector failed — fall back to GT during training
                    if self.training:
                        use_detector = False
                    else:
                        continue

            if not use_detector:
                # Ground-truth path (training only, annealed away over time)
                ctx_input_positions = context["input_positions"][bi]
                ctx_input_abacus = context["input_abacus"][bi]
                ctx_pred_positions = context["prediction_positions"][bi]
                ctx_expression_ops = context["expression_ops"][bi]
                ctx_n_operands = int(context["num_operands"][bi].item())
                ctx_n_ops = int(context["num_ops"][bi].item())
            else:
                dev = work.device
                ctx_input_positions = torch.tensor(det_ctx["input_positions"], dtype=torch.long, device=dev)
                ctx_input_abacus = torch.tensor(det_ctx["input_abacus"], dtype=torch.long, device=dev)
                ctx_expression_ops = torch.tensor(det_ctx["expression_ops"], dtype=torch.long, device=dev)
                ctx_n_operands = det_ctx["num_operands"]
                ctx_n_ops = det_ctx["num_ops"]
                self.state.expression_ops[bi] = ctx_expression_ops
                self.state.n_operands[bi] = ctx_n_operands
                self.state.n_ops[bi] = ctx_n_ops
                # Use dummy positions — the encoder just needs to know it should
                # produce output. The decoder's ResultPositionPredictor determines
                # where output actually goes.
                ctx_pred_positions = torch.arange(OUT_WIDTH, dtype=torch.long, device=dev)

            if ctx_n_operands == 0 or ctx_n_ops == 0:
                continue

            encoder_logits_map, position_digits, out_digits, min_conf = self._run_program(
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

        # Return hidden states UNCHANGED — decoder injection happens at the late layer
        return hidden_states

    def _device(self) -> torch.device:
        return self.digit_classifier[0].weight.device

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss that teaches digit_classifier to read operand digits correctly."""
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
                start = oi * MAX_DIGITS_PER_OPERAND
                valid_info = []
                for j in range(MAX_DIGITS_PER_OPERAND):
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

    def detector_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute expression detector supervision loss using cached hidden states."""
        if self.state.early_hidden_states is None:
            return torch.tensor(0.0, device=self._device())
        return expression_detector_loss(self.expression_detector, self.state.early_hidden_states, batch)


class ArithmeticDecoder(nn.Module):
    """Late-layer decoder: injects result digits into hidden states.

    Runs at a late transformer layer where hidden states carry the semantic
    "about to produce the answer" signal. Reads computed digits from shared
    state and injects decoder(one_hot) scaled by logit_scale into hidden states
    at result positions.
    """

    def __init__(self, state: ArithmeticProgramState):
        super().__init__()
        self.state = state
        self.detector_prob: float = 0.0  # anneal from 0 (all GT) to 1 (all detector)
        self.decoder = nn.Linear(10, GPT2_DIM, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("logit_boost", torch.tensor(20.0))

        self.result_predictor = ResultPositionPredictor(GPT2_DIM)

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        if context is None:
            self.state.late_hidden_states = None
            return hidden_states

        is_arith = context.get("is_general_arithmetic")
        if is_arith is None or not bool(is_arith.any().item()):
            self.state.late_hidden_states = None
            return hidden_states

        batch_size = int(is_arith.shape[0])
        work = hidden_states
        batch_first = True
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)
            batch_first = False

        # Cache for result predictor loss computation
        self.state.late_hidden_states = work.detach()

        active = torch.where(is_arith)[0].tolist()
        for bi in active:
            # Skip if encoder didn't produce results for this sample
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

            # Decoder injection: add decoder output to hidden states at result positions
            if position_digits:
                seq_len = work.size(1)
                for pos, digit in position_digits.items():
                    if 0 <= pos < seq_len:
                        one_hot = F.one_hot(
                            torch.tensor(digit, device=work.device), 10
                        ).float()
                        injection = self.logit_scale * self.decoder(one_hot)
                        if batch_first:
                            hidden_states[bi, pos] = hidden_states[bi, pos] + injection
                        else:
                            hidden_states[pos, bi] = hidden_states[pos, bi] + injection

        return hidden_states

    def _device(self) -> torch.device:
        return self.decoder.weight.device

    def decoder_supervision_loss(
        self, lm_head_weight: torch.Tensor, digit_token_ids: list[int]
    ) -> torch.Tensor:
        """Cross-entropy loss that trains the decoder to project result digits into token space."""
        if not self.state.output_digits:
            return torch.tensor(0.0, device=self._device())
        dev = self._device()
        logits_list: list[torch.Tensor] = []
        targets: list[int] = []
        for bi, out_digits in self.state.output_digits.items():
            if not out_digits:
                continue
            for digit in out_digits[:OUT_WIDTH]:
                one_hot = F.one_hot(torch.tensor(digit, device=dev), 10).float()
                dec_out = self.decoder(one_hot)
                vocab_logits = dec_out @ lm_head_weight.detach().T
                logits_list.append(vocab_logits)
                targets.append(digit_token_ids[digit])
        if not logits_list:
            return torch.tensor(0.0, device=self._device())
        logits_stack = torch.stack(logits_list)
        target_tensor = torch.tensor(targets, device=logits_stack.device)
        return F.cross_entropy(logits_stack, target_tensor)

    def result_pred_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute result position predictor loss using cached late hidden states."""
        if self.state.late_hidden_states is None:
            return torch.tensor(0.0, device=self._device())
        return result_predictor_loss(self.result_predictor, self.state.late_hidden_states, batch)


class GPT2BlockWithArithmeticEncoder(nn.Module):
    """Wraps an early GPT-2 block with the ArithmeticEncoder."""

    def __init__(self, block: nn.Module, encoder: ArithmeticEncoder):
        super().__init__()
        self.block = block
        self.program = encoder
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program(outputs, self.context)
        hidden = self.program(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])


class GPT2BlockWithArithmeticDecoder(nn.Module):
    """Wraps a late GPT-2 block with the ArithmeticDecoder."""

    def __init__(self, block: nn.Module, decoder_module: ArithmeticDecoder):
        super().__init__()
        self.block = block
        self.program = decoder_module
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program(outputs, self.context)
        hidden = self.program(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])
