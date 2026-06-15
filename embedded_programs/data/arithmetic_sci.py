"""
Data generation, tokenization, and sample building for arithmetic_sci.

Builds training samples for arithmetic expressions in scientific notation
(mantissa + exponent). Combines the expression rendering from data/arithmetic.py
with the sci-number tokenization pattern from data/physics.py.
"""
import random
from typing import Any

import torch

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Expr,
    Num,
    collect_leaves,
    _count_ops,
    parse_expression,
)
from embedded_programs.compiled_models.arithmetic.arithmetic_sci import (
    SCI_MAX_OPERANDS,
    SCI_MAX_OPS,
    SCI_ARITH_OUT_WIDTH,
    SCI_INPUT_POS_SIZE,
    SCI_DIGITS_PER_GROUP,
    generate_expression_sci,
    compile_and_run_sci,
)
from embedded_programs.compiled_models.physics.physics import (
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    EXPONENT_SIGN,
    EXPONENT_ABACUS_OFFSET,
    SCI_OUT_WIDTH,
)
from embedded_programs.constants import SEQ_LEN
from embedded_programs.data.arithmetic import (
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
    _linearize_ops,
)
from embedded_programs.embeddings.abacus import compute_abacus_positions


ARITH_SCI_TRAIN_TEMPLATES = (
    ("Calculate ", " . The answer is ", " ."),
    ("What is ", " ? Answer : ", " ."),
    ("Evaluate ", " = ", " ."),
    ("Compute ", " . Result : ", " ."),
    ("", " = ", ""),
    ("Solve : ", " = ", " ."),
    ("The expression ", " evaluates to ", " ."),
    ("Find the value of ", " . It equals ", " ."),
)

ARITH_SCI_NOVEL_TEMPLATES = (
    ("A calculator shows ", " . What number is displayed ? ", " ."),
    ("What does ", " equal ? The result is ", " ."),
    ("Determine the value : ", " . Answer : ", " ."),
    ("Work out ", " . The solution is ", " ."),
)

OP_CHARS = {'+': '+', '-': '-', '*': '*', '/': '/'}


def _render_sci_number(mantissa: int, exponent: int) -> str:
    """Render a sci number as space-separated tokens: '3 e 2' or '1 5 e - 1'."""
    m_str = str(abs(mantissa)) if mantissa != 0 else "0"
    parts = list(m_str)
    parts.append("e")
    if exponent < 0:
        parts.append("-")
    e_str = str(abs(exponent)) if exponent != 0 else "0"
    parts.extend(list(e_str))
    return " ".join(parts)


def _render_expression_sci(ast: Expr, mantissas: list[int], exponents: list[int]) -> str:
    """Render an AST with sci numbers."""
    leaf_idx = [0]

    def _render(node: Expr) -> str:
        if isinstance(node, Num):
            i = leaf_idx[0]
            leaf_idx[0] += 1
            return _render_sci_number(mantissas[i], exponents[i])
        left = _render(node.left)
        right = _render(node.right)
        return f"{left} {node.op} {right}"

    return _render(ast)


class ArithmeticSciEncoder:
    """Tokenizer and sample builder for sci-notation arithmetic expressions."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.segment_cache: dict[str, list[int]] = {}

    def encode_segment(self, text: str) -> list[int]:
        if text not in self.segment_cache:
            self.segment_cache[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return list(self.segment_cache[text])

    def _tokenize_sci_number(
        self,
        mantissa: int,
        exponent: int,
        preceding_segment_ids: list[int],
        training: bool,
        rng: random.Random,
    ) -> tuple[list[int], list[int], list[int], list[int], list[int], int]:
        """Tokenize a sci-format number. Same pattern as PhysicsDataEncoder._tokenize_sci_number.

        Returns:
            digit_ids, mantissa_positions, mantissa_abacus,
            exp_positions, exp_abacus, sign_position
        """
        m_str = str(abs(mantissa)) if mantissa != 0 else "0"
        e_str = str(abs(exponent)) if exponent != 0 else "0"

        all_token_ids: list[int] = []
        mantissa_positions: list[int] = []

        for di, ch in enumerate(m_str):
            leading_space = (not preceding_segment_ids and di == 0) or di > 0
            tok_text = f" {ch}" if leading_space else ch
            tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
            mantissa_positions.append(len(all_token_ids) + len(tid) - 1)
            all_token_ids.extend(tid)

        m_width = len(m_str)
        mantissa_abacus = compute_abacus_positions(
            list(range(m_width)), m_width, training=training, rng=rng
        )

        # "e" separator
        e_sep_ids = self.tokenizer.encode(" e", add_special_tokens=False)
        all_token_ids.extend(e_sep_ids)

        # Sign (only for negative exponents)
        sign_position = -1
        if exponent < 0:
            sign_ids = self.tokenizer.encode(" -", add_special_tokens=False)
            sign_position = len(all_token_ids) + len(sign_ids) - 1
            all_token_ids.extend(sign_ids)

        # Exponent digits
        exp_positions: list[int] = []
        for di, ch in enumerate(e_str):
            tok_text = f" {ch}"
            tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
            exp_positions.append(len(all_token_ids) + len(tid) - 1)
            all_token_ids.extend(tid)

        e_width = len(e_str)
        exp_abacus = compute_abacus_positions(
            list(range(e_width)), e_width, training=training, rng=rng
        )
        exp_abacus = [a + EXPONENT_ABACUS_OFFSET for a in exp_abacus]

        return all_token_ids, mantissa_positions, mantissa_abacus, exp_positions, exp_abacus, sign_position

    def build_sample(
        self,
        rng: random.Random,
        num_operands: int | None = None,
        templates: tuple[tuple[str, str, str], ...] | None = None,
        training: bool = True,
        ops_allowed: list[str] | None = None,
    ) -> dict[str, Any]:
        if templates is None:
            templates = ARITH_SCI_TRAIN_TEMPLATES

        ast, mantissas, exponents, result_m, result_e = generate_expression_sci(
            rng, num_operands, ops_allowed=ops_allowed
        )
        leaves = collect_leaves(ast)
        n_inputs = len(leaves)

        prefix, infix, suffix = rng.choice(templates)

        # Build token sequence
        prefix_ids = self.encode_segment(prefix) if prefix else []
        infix_ids = self.encode_segment(infix) if infix else []
        suffix_ids = self.encode_segment(suffix) if suffix else []

        token_ids: list[int] = list(prefix_ids)
        input_group_info: list[dict] = []
        operator_positions: list[int] = []
        operator_types: list[int] = []
        op_char_to_code = {'+': OP_ADD, '-': OP_SUB, '*': OP_MUL, '/': OP_DIV}

        # Walk the AST in infix order to emit operands and operators.
        # Cannot split rendered string by spaces because '-' is ambiguous
        # (subtraction operator vs negative exponent sign).
        #
        # preceding_seg tracks the segment just before each operand so
        # _tokenize_sci_number can decide whether the first digit needs a
        # leading space.  Non-empty means the segment already ends with a
        # space token (template text like "Compute "), so the first digit
        # should NOT add its own space.  Empty ([]) means nothing precedes
        # this operand and _tokenize_sci_number must add a leading space.
        # After an operator like " +", there is no trailing space, so we
        # pass [] to get the leading space on the next operand's first digit.
        operand_idx = [0]
        preceding_seg = [prefix_ids]  # mutable cell for nested closure

        def _tokenize_ast_infix(node: Expr) -> None:
            if isinstance(node, Num):
                oi = operand_idx[0]
                operand_idx[0] += 1
                offset = len(token_ids)
                (digit_ids, m_pos, m_abacus, e_pos, e_abacus,
                 sign_pos) = self._tokenize_sci_number(
                    mantissas[oi], exponents[oi], preceding_seg[0],
                    training, rng
                )
                m_pos_abs = [p + offset for p in m_pos]
                e_pos_abs = [p + offset for p in e_pos]
                sign_pos_abs = (sign_pos + offset) if sign_pos >= 0 else -1
                token_ids.extend(digit_ids)
                input_group_info.append({
                    "m_pos": m_pos_abs,
                    "m_abacus": m_abacus,
                    "sign_pos": sign_pos_abs,
                    "e_pos": e_pos_abs,
                    "e_abacus": e_abacus,
                })
                return

            _tokenize_ast_infix(node.left)

            # Emit operator — e.g. " +" has no trailing space, so the
            # next operand must add its own leading space (preceding=[]).
            op_tids = self.encode_segment(f" {node.op}")
            op_pos = len(token_ids) + len(op_tids) - 1
            operator_positions.append(op_pos)
            operator_types.append(op_char_to_code[node.op])
            token_ids.extend(op_tids)
            preceding_seg[0] = []  # signal: next operand needs leading space

            _tokenize_ast_infix(node.right)

        _tokenize_ast_infix(ast)

        # Infix
        token_ids.extend(infix_ids)

        # Output sci number
        out_offset = len(token_ids)
        (out_digit_ids, out_m_pos, out_m_abacus, out_e_pos, out_e_abacus,
         out_sign_pos) = self._tokenize_sci_number(
            result_m, result_e, infix_ids, training, rng
        )
        out_m_pos_abs = [p + out_offset for p in out_m_pos]
        out_e_pos_abs = [p + out_offset for p in out_e_pos]
        out_sign_pos_abs = (out_sign_pos + out_offset) if out_sign_pos >= 0 else -1
        token_ids.extend(out_digit_ids)

        # Suffix
        token_ids.extend(suffix_ids)

        # Build output positions (mantissa + sign + exponent)
        out_all_positions = out_m_pos_abs[:]
        if out_sign_pos_abs >= 0:
            out_all_positions.append(out_sign_pos_abs)
        out_all_positions.extend(out_e_pos_abs)

        result_positions: list[int] = []
        seen: set[int] = set()
        for pos in out_all_positions:
            if pos >= 0 and pos not in seen:
                result_positions.append(pos)
                seen.add(pos)

        result_token_ids_list = [token_ids[pos] for pos in result_positions]

        prediction_positions = [pos - 1 for pos in result_positions]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        if len(token_ids) > SEQ_LEN:
            raise ValueError(f"Arithmetic sci sample length {len(token_ids)} exceeds {SEQ_LEN}.")

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        # Build padded input positions and abacus arrays
        # Layout per group: [mantissa_0..8, sign, exponent_0..8] = 19 positions
        padded_input_pos = [-1] * SCI_INPUT_POS_SIZE
        padded_input_abacus = [0] * SCI_INPUT_POS_SIZE
        padded_input_vals = [-1] * SCI_MAX_OPERANDS
        padded_input_exponents = [0] * SCI_MAX_OPERANDS

        for gi in range(min(len(input_group_info), SCI_MAX_OPERANDS)):
            info = input_group_info[gi]
            base = gi * SCI_DIGITS_PER_GROUP

            # Mantissa positions
            for mi, (pos, ab) in enumerate(zip(info["m_pos"], info["m_abacus"])):
                if mi < MAX_MANTISSA_DIGITS:
                    padded_input_pos[base + mi] = pos
                    padded_input_abacus[base + mi] = ab

            # Sign position
            if info["sign_pos"] >= 0:
                padded_input_pos[base + MAX_MANTISSA_DIGITS] = info["sign_pos"]
                padded_input_abacus[base + MAX_MANTISSA_DIGITS] = 0

            # Exponent positions
            exp_start = MAX_MANTISSA_DIGITS + EXPONENT_SIGN
            for ei, (pos, ab) in enumerate(zip(info["e_pos"], info["e_abacus"])):
                if ei < MAX_EXPONENT_DIGITS:
                    padded_input_pos[base + exp_start + ei] = pos
                    padded_input_abacus[base + exp_start + ei] = ab

            if gi < len(mantissas):
                padded_input_vals[gi] = mantissas[gi]
                padded_input_exponents[gi] = exponents[gi]

        # Output digits: mantissa + sign + exponent (same layout as physics sci)
        m_str = str(abs(result_m)) if result_m != 0 else "0"
        e_str = str(abs(result_e)) if result_e != 0 else "0"
        out_digits = [-1] * SCI_OUT_WIDTH
        for di, ch in enumerate(m_str):
            if di < MAX_MANTISSA_DIGITS:
                out_digits[di] = int(ch)
        out_digits[MAX_MANTISSA_DIGITS] = 1 if result_e < 0 else 0
        exp_start = MAX_MANTISSA_DIGITS + EXPONENT_SIGN
        for di, ch in enumerate(e_str):
            if di < MAX_EXPONENT_DIGITS:
                out_digits[exp_start + di] = int(ch)

        # Prediction/result positions padded to SCI_OUT_WIDTH
        pred_pos_padded = prediction_positions + [-1] * (SCI_OUT_WIDTH - len(prediction_positions))
        result_pos_padded = result_positions + [-1] * (SCI_OUT_WIDTH - len(result_positions))
        result_tid_padded = result_token_ids_list + [-1] * (SCI_OUT_WIDTH - len(result_token_ids_list))
        num_result_tokens = len(result_positions)

        # Expression ops (linearized)
        ops = _linearize_ops(ast, n_inputs)
        expression_ops = []
        for op_code, left_idx, right_idx, target_idx in ops:
            expression_ops.append([op_code, left_idx, right_idx, target_idx])
        while len(expression_ops) < SCI_MAX_OPS:
            expression_ops.append([OP_NOP, -1, -1, -1])

        # Pad operator positions/types
        op_pos_padded = list(operator_positions) + [-1] * (SCI_MAX_OPS - len(operator_positions))
        op_pos_padded = op_pos_padded[:SCI_MAX_OPS]
        op_types_padded = list(operator_types) + [-1] * (SCI_MAX_OPS - len(operator_types))
        op_types_padded = op_types_padded[:SCI_MAX_OPS]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "input_positions": padded_input_pos,
            "input_abacus": padded_input_abacus,
            "input_vals": padded_input_vals,
            "input_exponents": padded_input_exponents,
            "expression_ops": expression_ops,
            "num_operands": n_inputs,
            "num_ops": len(ops),
            "result_positions": result_pos_padded,
            "prediction_positions": pred_pos_padded,
            "result_token_ids": result_tid_padded,
            "num_result_tokens": num_result_tokens,
            "output_digits": out_digits,
            "output_mantissa": result_m,
            "output_exponent": result_e,
            "operator_positions": op_pos_padded,
            "operator_types": op_types_padded,
            "result_abacus": [0] * SCI_OUT_WIDTH,
            "is_arithmetic_sci": 1,
        }

    def build_language_example(self, chunk: torch.Tensor) -> dict[str, Any]:
        """Build a language-only padding example."""
        labels = chunk.clone()
        return {
            "input_ids": chunk.tolist(),
            "attention_mask": [1] * SEQ_LEN,
            "labels": labels.tolist(),
            "program_mask": [0] * SEQ_LEN,
            "input_positions": [-1] * SCI_INPUT_POS_SIZE,
            "input_abacus": [0] * SCI_INPUT_POS_SIZE,
            "input_vals": [-1] * SCI_MAX_OPERANDS,
            "input_exponents": [0] * SCI_MAX_OPERANDS,
            "expression_ops": [[OP_NOP, -1, -1, -1]] * SCI_MAX_OPS,
            "num_operands": 0,
            "num_ops": 0,
            "result_positions": [-1] * SCI_OUT_WIDTH,
            "prediction_positions": [-1] * SCI_OUT_WIDTH,
            "result_token_ids": [-1] * SCI_OUT_WIDTH,
            "num_result_tokens": 0,
            "output_digits": [-1] * SCI_OUT_WIDTH,
            "output_mantissa": -1,
            "output_exponent": 0,
            "operator_positions": [-1] * SCI_MAX_OPS,
            "operator_types": [-1] * SCI_MAX_OPS,
            "result_abacus": [0] * SCI_OUT_WIDTH,
            "is_arithmetic_sci": 0,
        }


def collate_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate a list of arithmetic_sci examples into a batch."""
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)

    batch["input_positions"] = torch.tensor([e["input_positions"] for e in examples], dtype=torch.long)
    batch["input_abacus"] = torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["input_exponents"] = torch.tensor([e["input_exponents"] for e in examples], dtype=torch.long)
    batch["expression_ops"] = torch.tensor([e["expression_ops"] for e in examples], dtype=torch.long)
    batch["num_operands"] = torch.tensor([e["num_operands"] for e in examples], dtype=torch.long)
    batch["num_ops"] = torch.tensor([e["num_ops"] for e in examples], dtype=torch.long)
    batch["result_positions"] = torch.tensor([e["result_positions"] for e in examples], dtype=torch.long)
    batch["prediction_positions"] = torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long)
    batch["result_token_ids"] = torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["output_mantissa"] = torch.tensor([e["output_mantissa"] for e in examples], dtype=torch.long)
    batch["output_exponent"] = torch.tensor([e["output_exponent"] for e in examples], dtype=torch.long)
    batch["operator_positions"] = torch.tensor([e["operator_positions"] for e in examples], dtype=torch.long)
    batch["operator_types"] = torch.tensor([e["operator_types"] for e in examples], dtype=torch.long)
    batch["result_abacus"] = torch.tensor([e["result_abacus"] for e in examples], dtype=torch.long)
    batch["is_arithmetic_sci"] = torch.tensor(
        [e["is_arithmetic_sci"] for e in examples], dtype=torch.bool
    )
    return batch
