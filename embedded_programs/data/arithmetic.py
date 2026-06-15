import re
import random
from typing import Any, Iterable

import numpy as np
import torch
from transformers import GPT2TokenizerFast

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Expr,
    Num,
    collect_leaves,
    evaluate_ast,
    generate_expression,
    parse_expression,
    compile_and_run,
    _count_ops,
)
from embedded_programs.constants import SEQ_LEN
from embedded_programs.data.addition import AdditionEncoder, spaced_digits, count_carries, carry_bucket
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.embeddings.abacus import compute_abacus_positions

MAX_OPERANDS = 20
MAX_DIGITS_PER_OPERAND = 3  # division can produce 3-digit dividends (up to 99*9=891)
MAX_OPS = 19
OUT_WIDTH = 7
OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NOP = 0, 1, 2, 3, -1

ARITH_TRAIN_TEMPLATES = (
    ("Calculate ", " . The answer is ", " ."),
    ("What is ", " ? Answer : ", " ."),
    ("Evaluate ", " = ", " ."),
    ("Compute ", " . Result : ", " ."),
    ("", " = ", ""),
    ("Solve : ", " = ", " ."),
    ("The expression ", " evaluates to ", " ."),
    ("Find the value of ", " . It equals ", " ."),
)

ARITH_NOVEL_TEMPLATES = (
    ("A calculator shows ", " . What number is displayed ? ", " ."),
    ("What does ", " equal ? The result is ", " ."),
    ("Determine the value : ", " . Answer : ", " ."),
    ("Work out ", " . The solution is ", " ."),
)

OP_CHARS = {'+': '+', '-': '-', '*': '*', '/': '/'}


def normalize_arithmetic_text(text: str, pad_width: int = MAX_DIGITS_PER_OPERAND) -> str:
    """Convert natural number formats to the model's space-separated digit format.

    E.g. "Calculate 12 + 34 . The answer is" -> "Calculate 0 1 2 + 0 3 4 . The answer is"

    Numbers are zero-padded to ``pad_width`` digits and each digit is space-separated.
    Numbers already in spaced-digit format are left unchanged.
    Numbers wider than ``pad_width`` are clamped to ``10**pad_width - 1``.
    """
    max_val = 10 ** pad_width - 1

    def _expand(value: int) -> str:
        value = min(value, max_val)
        return " ".join(f"{value:0{pad_width}d}")

    # Detect already-spaced digit groups: pad_width single digits separated by
    # single spaces (e.g. "0 1 2" for pad_width=3).  Protect these from expansion.
    spaced_pattern = r"(?<!\d)" + r"(\d)" + (r" (\d)" * (pad_width - 1)) + r"(?!\d)"
    # Check if the entire numeric content is already in spaced format
    spaced_groups = list(re.finditer(spaced_pattern, text))
    protected = set()
    for m in spaced_groups:
        for i in range(m.start(), m.end()):
            protected.add(i)

    # Now find all number tokens (\d+) and expand those not in protected ranges
    result_parts: list[str] = []
    last_end = 0
    for m in re.finditer(r'\d+', text):
        start, end = m.start(), m.end()
        # Check if this match overlaps with any protected range
        if any(i in protected for i in range(start, end)):
            # Already in spaced format, leave as-is
            result_parts.append(text[last_end:end])
        else:
            result_parts.append(text[last_end:start])
            result_parts.append(_expand(int(m.group(0))))
        last_end = end
    result_parts.append(text[last_end:])
    return "".join(result_parts)


def render_expression(ast: Expr, pad_width: int = MAX_DIGITS_PER_OPERAND) -> str:
    if isinstance(ast, Num):
        return f"{ast.value:0{pad_width}d}"
    left = render_expression(ast.left, pad_width)
    right = render_expression(ast.right, pad_width)
    return f"{left} {ast.op} {right}"


def _linearize_ops(ast: Expr, n_inputs: int) -> list[tuple[int, int, int, int]]:
    ops = []
    next_idx = [n_inputs]

    def walk(node: Expr, leaf_idx: list) -> int:
        if isinstance(node, Num):
            idx = leaf_idx[0]
            leaf_idx[0] += 1
            return idx

        left_idx = walk(node.left, leaf_idx)
        right_idx = walk(node.right, leaf_idx)
        target_idx = next_idx[0]
        next_idx[0] += 1

        op_code = {'+': OP_ADD, '-': OP_SUB, '*': OP_MUL, '/': OP_DIV}[node.op]
        ops.append((op_code, left_idx, right_idx, target_idx))
        return target_idx

    walk(ast, [0])
    return ops


class GeneralArithmeticEncoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.segment_cache: dict[str, list[int]] = {}
        self.digit_token_cache: dict[tuple[str, bool], list[int]] = {}

    def encode_segment(self, text: str) -> list[int]:
        if text not in self.segment_cache:
            normalized = normalize_arithmetic_text(text)
            self.segment_cache[text] = self.tokenizer.encode(normalized, add_special_tokens=False)
        return list(self.segment_cache[text])

    def encode_digit(self, digit: str, leading_space: bool) -> list[int]:
        key = (digit, leading_space)
        if key not in self.digit_token_cache:
            token_text = f" {digit}" if leading_space else digit
            token_ids = self.tokenizer.encode(token_text, add_special_tokens=False)
            if len(token_ids) not in (1, 2):
                raise ValueError(f"Digit '{token_text}' tokenized into {token_ids}, expected 1 or 2 tokens.")
            self.digit_token_cache[key] = token_ids
        return list(self.digit_token_cache[key])

    def encode_digits(self, digits: Iterable[str], leading_space: bool) -> tuple[list[int], list[int]]:
        token_ids: list[int] = []
        positions: list[int] = []
        for index, digit in enumerate(digits):
            tids = self.encode_digit(digit, leading_space=(leading_space or index > 0))
            token_ids.extend(tids)
            positions.append(len(token_ids) - 1)
        return token_ids, positions

    def build_sample(
        self,
        rng: random.Random,
        num_operands: int | None = None,
        templates: tuple[tuple[str, str, str], ...] | None = None,
        training: bool = True,
        ops_allowed: list[str] | None = None,
    ) -> dict[str, Any]:
        if templates is None:
            templates = ARITH_TRAIN_TEMPLATES

        gen_ast, _ = generate_expression(rng, num_operands, ops_allowed=ops_allowed)
        expr_str = render_expression(gen_ast, pad_width=MAX_DIGITS_PER_OPERAND)

        # Re-parse with standard precedence so the AST matches what the
        # text actually says (e.g. "A + B * C" → A + (B*C), not (A+B)*C).
        import re as _re
        expr_tokens = _re.findall(r'\d+|[+\-*/]', expr_str)
        ast = parse_expression(expr_tokens)
        result_int = max(0, compile_and_run(ast))
        # Clamp to OUT_WIDTH digits
        max_val = 10**OUT_WIDTH - 1
        result_int = min(result_int, max_val)
        leaves = collect_leaves(ast)
        n_inputs = len(leaves)

        result_str = f"{result_int:0{OUT_WIDTH}d}"

        prefix, infix, suffix = rng.choice(templates)

        prefix_ids = self.encode_segment(prefix)
        infix_ids = self.encode_segment(infix)
        suffix_ids = self.encode_segment(suffix)

        expr_tokens, expr_positions = self._tokenize_expression(
            expr_str, leading_space=not prefix_ids
        )
        r_ids, r_local_pos = self.encode_digits(result_str, leading_space=not infix_ids)

        token_ids = prefix_ids + expr_tokens + infix_ids + r_ids + suffix_ids

        expr_offset = len(prefix_ids)
        r_offset = len(prefix_ids) + len(expr_tokens) + len(infix_ids)

        input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        input_vals = [-1] * MAX_OPERANDS

        operand_digit_positions, raw_op_positions, raw_op_types = self._find_operand_positions(
            expr_str, expr_tokens, expr_offset, leading_space=not prefix_ids
        )

        for oi, leaf in enumerate(leaves):
            if oi >= MAX_OPERANDS:
                break
            input_vals[oi] = leaf.value
            digit_str = f"{leaf.value:0{MAX_DIGITS_PER_OPERAND}d}"
            if oi < len(operand_digit_positions):
                digit_pos_list = operand_digit_positions[oi]
                abacus = compute_abacus_positions(
                    list(range(len(digit_pos_list))), len(digit_pos_list),
                    training=training, rng=rng,
                )
                for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
                    slot = oi * MAX_DIGITS_PER_OPERAND + di
                    if slot < len(input_positions):
                        input_positions[slot] = pos
                        input_abacus[slot] = ab_val

        r_digit_token_positions = [p + r_offset for p in r_local_pos]
        result_token_set: list[int] = []
        seen: set[int] = set()
        for pos in r_digit_token_positions:
            if pos >= 0 and pos not in seen:
                result_token_set.append(pos)
                seen.add(pos)
        result_positions = result_token_set
        result_token_ids_list = [token_ids[pos] for pos in result_positions]

        prediction_positions = [p - 1 for p in result_positions]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        if len(token_ids) > SEQ_LEN:
            raise ValueError(f"Arithmetic sample length {len(token_ids)} exceeds {SEQ_LEN}.")

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
        result_token_ids_padded = result_token_ids_list + [-1] * (OUT_WIDTH - len(result_token_ids_list))
        prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))
        num_result_tokens = len(result_positions)

        ops = _linearize_ops(ast, n_inputs)
        expression_ops = []
        for op_code, left_idx, right_idx, target_idx in ops:
            expression_ops.append([op_code, left_idx, right_idx, target_idx])
        while len(expression_ops) < MAX_OPS:
            expression_ops.append([OP_NOP, -1, -1, -1])

        output_digits = [int(c) for c in result_str]
        while len(output_digits) < OUT_WIDTH:
            output_digits = [-1] * (OUT_WIDTH - len(output_digits)) + output_digits

        r_abacus = compute_abacus_positions(
            list(range(OUT_WIDTH)), OUT_WIDTH, training=training, rng=rng,
        )

        # Pad operator positions/types to MAX_OPS
        operator_positions = list(raw_op_positions) + [-1] * (MAX_OPS - len(raw_op_positions))
        operator_positions = operator_positions[:MAX_OPS]
        operator_types = list(raw_op_types) + [-1] * (MAX_OPS - len(raw_op_types))
        operator_types = operator_types[:MAX_OPS]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "input_positions": input_positions,
            "input_abacus": input_abacus,
            "input_vals": input_vals,
            "expression_ops": expression_ops,
            "num_operands": n_inputs,
            "num_ops": len(ops),
            "result_positions": result_positions_padded,
            "prediction_positions": prediction_positions_padded,
            "result_token_ids": result_token_ids_padded,
            "num_result_tokens": num_result_tokens,
            "output_digits": output_digits,
            "output_val": result_int,
            "result_abacus": r_abacus,
            "operator_positions": operator_positions,
            "operator_types": operator_types,
            "is_general_arithmetic": 1,
        }

    def _tokenize_expression(
        self, expr_str: str, leading_space: bool
    ) -> tuple[list[int], list[int]]:
        token_ids = []
        positions = []
        parts = expr_str.split(' ')
        first = True
        for part in parts:
            if part in OP_CHARS:
                tok = self.encode_segment(f" {part}")
                token_ids.extend(tok)
            else:
                toks, pos = self.encode_digits(part, leading_space=(leading_space if first else True))
                base = len(token_ids)
                token_ids.extend(toks)
                positions.extend([base + p for p in pos])
                first = False
        return token_ids, positions

    def _find_operand_positions(
        self, expr_str: str, expr_tokens: list[int], offset: int,
        leading_space: bool = False,
    ) -> tuple[list[list[int]], list[int], list[int]]:
        """Return (operand_digit_positions, operator_positions, operator_types).

        Re-tokenizes the expression to get correct token counts, handling
        tokenizers where space-prefixed digits produce 2 tokens (e.g. Llama).
        """
        operand_positions = []
        op_positions: list[int] = []
        op_types: list[int] = []
        op_char_to_code = {'+': OP_ADD, '-': OP_SUB, '*': OP_MUL, '/': OP_DIV}
        parts = expr_str.split(' ')
        token_idx = 0
        first_operand = True
        for part in parts:
            if part in OP_CHARS:
                n_toks = len(self.encode_segment(f" {part}"))
                # Operator position is the last token of the operator encoding
                op_positions.append(offset + token_idx + n_toks - 1)
                op_types.append(op_char_to_code[part])
                token_idx += n_toks
            else:
                # Match the same leading_space logic as _tokenize_expression
                ls = leading_space if first_operand else True
                toks, pos = self.encode_digits(part, leading_space=ls)
                digit_positions = [offset + token_idx + p for p in pos]
                operand_positions.append(digit_positions)
                token_idx += len(toks)
                first_operand = False
        return operand_positions, op_positions, op_types


def collate_general_arithmetic(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["input_positions"] = torch.tensor([e["input_positions"] for e in examples], dtype=torch.long)
    batch["input_abacus"] = torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["expression_ops"] = torch.tensor([e["expression_ops"] for e in examples], dtype=torch.long)
    batch["num_operands"] = torch.tensor([e["num_operands"] for e in examples], dtype=torch.long)
    batch["num_ops"] = torch.tensor([e["num_ops"] for e in examples], dtype=torch.long)
    batch["result_positions"] = torch.tensor([e["result_positions"] for e in examples], dtype=torch.long)
    batch["prediction_positions"] = torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long)
    batch["result_token_ids"] = torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["output_val"] = torch.tensor([e["output_val"] for e in examples], dtype=torch.long)
    batch["result_abacus"] = torch.tensor([e["result_abacus"] for e in examples], dtype=torch.long)
    batch["operator_positions"] = torch.tensor([e["operator_positions"] for e in examples], dtype=torch.long)
    batch["operator_types"] = torch.tensor([e["operator_types"] for e in examples], dtype=torch.long)
    batch["is_general_arithmetic"] = torch.tensor(
        [e["is_general_arithmetic"] for e in examples], dtype=torch.bool
    )
    return batch


class InferenceContextParser:
    """Reconstruct program metadata from token IDs at inference time.

    Works at the token level: identifies digit tokens and operator tokens,
    groups digits into operands, builds the AST, and computes all metadata
    needed by the embedded program — no ground-truth required.
    """

    def __init__(self, tokenizer: GPT2TokenizerFast):
        self.tokenizer = tokenizer
        self._encoder = GeneralArithmeticEncoder(tokenizer)
        # Build lookup tables for digit and operator tokens
        self._digit_token_ids: dict[int, int] = {}  # token_id -> digit value
        for d in range(10):
            # Space-prefixed digit tokens (how the encoder creates them)
            tid = tokenizer.encode(f" {d}", add_special_tokens=False)
            if len(tid) == 1:
                self._digit_token_ids[tid[0]] = d
            # Bare digit tokens
            tid = tokenizer.encode(str(d), add_special_tokens=False)
            if len(tid) == 1:
                self._digit_token_ids[tid[0]] = d

        self._op_token_ids: dict[int, str] = {}  # token_id -> operator char
        for op in ['+', '-', '*', '/']:
            tid = tokenizer.encode(f" {op}", add_special_tokens=False)
            if len(tid) == 1:
                self._op_token_ids[tid[0]] = op

    def normalize_and_tokenize(self, text: str) -> list[int]:
        """Normalize natural-format arithmetic text and tokenize it.

        Converts e.g. "Calculate 12 + 34 . The answer is" into token IDs
        using the same per-digit encoding the model was trained with.

        Returns the token IDs matching what GeneralArithmeticEncoder would
        produce for an equivalent expression.
        """
        normalized = normalize_arithmetic_text(text)
        # Find the expression region: the longest run of spaced digits and operators.
        # Expression tokens look like: "0 1 2 + 0 3 4" (pad_width digits per operand).
        # We identify operand groups and operators, then encode prefix/expression/suffix
        # using the same methods as GeneralArithmeticEncoder.
        op_pattern = r'[+\-*/]'
        digit_group_pattern = r'\d(?:\s\d)*'
        # Match the full expression: digit_group (op digit_group)+
        expr_pattern = (
            rf'({digit_group_pattern})'
            rf'(?:\s+({op_pattern})\s+({digit_group_pattern}))*'
        )
        # Find all digit-group and operator sequences to locate expression span
        token_pattern = rf'({digit_group_pattern})|({op_pattern})'
        tokens = list(re.finditer(token_pattern, normalized))
        if not tokens:
            return self.tokenizer.encode(normalized, add_special_tokens=False)

        # Find the longest num (op num)+ subsequence in the token list
        best_start = -1
        best_len = 0
        for si in range(len(tokens)):
            if tokens[si].group(1) is None:  # not a digit group
                continue
            length = 1
            j = si + 1
            while (j + 1 < len(tokens)
                   and tokens[j].group(2) is not None  # operator
                   and tokens[j + 1].group(1) is not None):  # digit group
                length += 2
                j += 2
            if length > best_len:
                best_start = si
                best_len = length

        if best_start < 0:
            return self.tokenizer.encode(normalized, add_special_tokens=False)

        expr_tokens = tokens[best_start:best_start + best_len]
        expr_start = expr_tokens[0].start()
        expr_end = expr_tokens[-1].end()

        # Extract prefix, expression, suffix
        prefix_text = normalized[:expr_start]
        expr_text = normalized[expr_start:expr_end]
        suffix_text = normalized[expr_end:]

        # Build the expression string in the format _tokenize_expression expects:
        # "012 + 034" (digits concatenated per operand, space-separated from ops)
        parts = []
        for t in expr_tokens:
            if t.group(1) is not None:  # digit group like "0 1 2"
                digits = t.group(0).replace(' ', '')
                parts.append(digits)
            else:  # operator
                parts.append(t.group(0))
        compact_expr = ' '.join(parts)  # "012 + 034"

        # Encode each segment
        enc = self._encoder
        prefix_ids = enc.encode_segment(prefix_text) if prefix_text else []
        expr_ids, _ = enc._tokenize_expression(compact_expr, leading_space=not prefix_ids)
        suffix_ids = enc.encode_segment(suffix_text) if suffix_text else []

        result = prefix_ids + expr_ids + suffix_ids
        # The model expects a trailing space before result digits (all training
        # infixes end with one).  Append a space token if not already present.
        space_tid = self.tokenizer.encode(" ", add_special_tokens=False)
        if result and result[-1] != space_tid[-1]:
            result.extend(space_tid)
        return result

    def parse(self, token_ids: list[int], prompt_length: int | None = None) -> dict[str, Any] | None:
        """Parse token_ids into program context, or None if no expression found.

        prompt_length: if provided, prediction_positions are anchored to this
        length (the original prompt before any generation), so that digit i
        always maps to position (prompt_length - 1 + i).
        """
        from embedded_programs.compiled_models.arithmetic.arithmetic import (
            parse_expression, collect_leaves, _count_ops,
        )

        # Scan tokens to find digit groups and operators
        # A digit group is consecutive digit tokens (separated by at most non-digit tokens)
        elements: list[tuple[str, Any, list[int]]] = []  # (type, value, positions)
        i = 0
        while i < len(token_ids):
            tid = token_ids[i]
            if tid in self._digit_token_ids:
                # Collect digit tokens into one operand, allowing gaps of 1
                # non-digit/non-operator token (handles Llama's space tokens
                # between digits: "0 1 2" → [space, 0, space, 1, space, 2])
                digit_positions: list[int] = []
                digits: list[int] = []
                digit_positions.append(i)
                digits.append(self._digit_token_ids[tid])
                i += 1
                while i < len(token_ids):
                    if token_ids[i] in self._digit_token_ids:
                        digit_positions.append(i)
                        digits.append(self._digit_token_ids[token_ids[i]])
                        i += 1
                    elif (token_ids[i] not in self._op_token_ids
                          and i + 1 < len(token_ids)
                          and token_ids[i + 1] in self._digit_token_ids):
                        # Skip one non-digit, non-operator gap token
                        i += 1
                    else:
                        break
                if len(digits) >= 1:
                    value = int("".join(str(d) for d in digits))
                    elements.append(("num", value, digit_positions))
            elif tid in self._op_token_ids:
                elements.append(("op", self._op_token_ids[tid], [i]))
                i += 1
            else:
                i += 1

        # Find the longest subsequence matching: num (op num)+
        # Also accept single operand expressions (e.g., "Compute 46")
        best_start = -1
        best_len = 0
        for si in range(len(elements)):
            if elements[si][0] != "num":
                continue
            length = 1
            j = si + 1
            while j + 1 < len(elements) and elements[j][0] == "op" and elements[j + 1][0] == "num":
                length += 2
                j += 2
            if length > best_len:
                best_start = si
                best_len = length

        if best_start < 0:
            return None

        expr_elements = elements[best_start:best_start + best_len]

        # Build AST via parse_expression
        expr_tokens: list[str] = []
        operand_positions: list[list[int]] = []
        for etype, val, positions in expr_elements:
            if etype == "num":
                expr_tokens.append(str(val))
                operand_positions.append(positions)
            else:
                expr_tokens.append(val)

        ast = parse_expression(expr_tokens)
        leaves = collect_leaves(ast)
        n_inputs = len(leaves)
        n_ops = _count_ops(ast)
        ops = _linearize_ops(ast, n_inputs)

        # Build input_positions and input_abacus
        input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        for oi, digit_pos_list in enumerate(operand_positions):
            if oi >= MAX_OPERANDS:
                break
            abacus = compute_abacus_positions(
                list(range(len(digit_pos_list))), len(digit_pos_list),
                training=False,
            )
            for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
                slot = oi * MAX_DIGITS_PER_OPERAND + di
                if slot < len(input_positions):
                    input_positions[slot] = pos
                    input_abacus[slot] = ab_val

        # Prediction positions: anchored to the original prompt length so that
        # during autoregressive generation, digit i always maps to the same
        # position regardless of how many tokens have been generated so far.
        anchor = prompt_length if prompt_length is not None else len(token_ids)
        prediction_positions = list(range(anchor - 1, anchor - 1 + OUT_WIDTH))
        prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))

        expression_ops = []
        for op_code, left_idx, right_idx, target_idx in ops:
            expression_ops.append([op_code, left_idx, right_idx, target_idx])
        while len(expression_ops) < MAX_OPS:
            expression_ops.append([OP_NOP, -1, -1, -1])

        return {
            "input_positions": input_positions,
            "input_abacus": input_abacus,
            "expression_ops": expression_ops,
            "num_operands": n_inputs,
            "num_ops": n_ops,
            "prediction_positions": prediction_positions_padded,
            "is_general_arithmetic": 1,
        }


class ArithmeticMixedBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = GeneralArithmeticEncoder(tokenizer)
        self.tokenizer = tokenizer
        self.ops_allowed: list[str] | None = None
        probe = [
            int(sum(self.encoder.build_sample(
                random.Random(seed + i),
                templates=ARITH_TRAIN_TEMPLATES,
            )["attention_mask"]))
            for i in range(64)
        ]
        avg_tokens = int(np.mean(probe))
        numerator = target_fraction * SEQ_LEN
        denominator = avg_tokens + target_fraction * (SEQ_LEN - avg_tokens)
        self.arith_probability = max(0.0, min(1.0, numerator / denominator))

    def set_ops_allowed(self, ops: list[str] | None) -> None:
        self.ops_allowed = ops

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.arith_probability:
                examples.append(self.encoder.build_sample(
                    self.rng, templates=ARITH_TRAIN_TEMPLATES, training=True,
                    ops_allowed=self.ops_allowed,
                ))
            else:
                examples.append(self._language_example())
        return collate_general_arithmetic(examples)

    def _language_example(self) -> dict[str, Any]:
        chunk = self.language_source.next_chunk()
        labels = chunk.clone()
        return {
            "input_ids": chunk.tolist(),
            "attention_mask": [1] * SEQ_LEN,
            "labels": labels.tolist(),
            "program_mask": [0] * SEQ_LEN,
            "input_positions": [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
            "input_abacus": [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
            "input_vals": [-1] * MAX_OPERANDS,
            "expression_ops": [[OP_NOP, -1, -1, -1]] * MAX_OPS,
            "num_operands": 0,
            "num_ops": 0,
            "result_positions": [-1] * OUT_WIDTH,
            "prediction_positions": [-1] * OUT_WIDTH,
            "result_token_ids": [-1] * OUT_WIDTH,
            "num_result_tokens": 0,
            "output_digits": [-1] * OUT_WIDTH,
            "output_val": -1,
            "result_abacus": [0] * OUT_WIDTH,
            "operator_positions": [-1] * MAX_OPS,
            "operator_types": [-1] * MAX_OPS,
            "is_general_arithmetic": 0,
        }
