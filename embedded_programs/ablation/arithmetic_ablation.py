"""
Ablation subclass for arithmetic: replaces compile_and_run(ast) with
TrainableArithmeticSolver.solve().
"""
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    ArithmeticEncoder,
    ArithmeticProgramState,
    digits_to_number,
    number_to_digits,
    _ops_to_ast,
    OP_NOP,
)
from embedded_programs.data.arithmetic import (
    MAX_DIGITS_PER_OPERAND,
    OUT_WIDTH,
)
from embedded_programs.ablation.trainable_solver import TrainableArithmeticSolver

import torch


class AblationArithmeticEncoder(ArithmeticEncoder):
    """ArithmeticEncoder with compile_and_run replaced by a trainable solver."""

    def __init__(self, state: ArithmeticProgramState):
        super().__init__(state)
        self.trainable_solver = TrainableArithmeticSolver()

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

        # --- ABLATION: use trainable solver instead of compile_and_run ---
        result = self.trainable_solver.solve(input_vals, ops_list, n_operands, len(ops_list))
        result = max(0, result)
        result = min(result, 10**OUT_WIDTH - 1)

        out_digits = number_to_digits(result, OUT_WIDTH)

        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p < hidden_states.size(0)]
        for digit, pos in zip(out_digits[:len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, out_digits, min_conf
