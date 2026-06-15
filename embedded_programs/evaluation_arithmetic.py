"""Shared arithmetic evaluation functions for both hybrid and baseline models.

Extracted from scripts/train/gpt2_arithmetic/train_gpt2_arithmetic.py so that
benchmark scripts can reuse the same evaluation logic.
"""
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from embedded_programs.constants import DTYPE, SEQ_LEN
from embedded_programs.data.arithmetic import (
    ARITH_TRAIN_TEMPLATES,
    ARITH_NOVEL_TEMPLATES,
    GeneralArithmeticEncoder,
    InferenceContextParser,
    OUT_WIDTH,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    SYNTH_MULTI_TRAIN_TEMPLATES,
    SYNTH_MULTI_NOVEL_TEMPLATES,
    build_synthetic_sample,
    build_multi_op_synthetic_sample,
    build_asdiv_sample,
)

EVAL_BATCH_SIZE = 64
INPUT_POS_SIZE = MAX_OPERANDS * MAX_DIGITS_PER_OPERAND
OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def build_language_only_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Build a batch with all arithmetic metadata zeroed out."""
    bs = input_ids.shape[0]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "is_general_arithmetic": torch.zeros(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, OUT_WIDTH), dtype=torch.long),
        "synth_op": torch.full((bs,), -1, dtype=torch.long),
        "synth_ops": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
    }


def _build_inference_batch(
    tokenizer: PreTrainedTokenizerBase,
    parser: InferenceContextParser,
    sequences: list[list[int]],
    prompt_lengths: list[int] | None = None,
    synth_ops: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Build a batch using parsed metadata from token sequences (no ground truth)."""
    max_len = SEQ_LEN
    bs = len(sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    parsed_contexts: list[dict[str, Any]] = []

    for i, seq in enumerate(sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        mask_rows.append([0] * max_len)

        pl = prompt_lengths[i] if prompt_lengths is not None else None
        ctx = parser.parse(seq, prompt_length=pl)
        if ctx is None:
            ctx = {
                "input_positions": [-1] * INPUT_POS_SIZE,
                "input_abacus": [0] * INPUT_POS_SIZE,
                "expression_ops": [[OP_NOP, -1, -1, -1]] * MAX_OPS,
                "num_operands": 0,
                "num_ops": 0,
                "prediction_positions": [-1] * OUT_WIDTH,
                "is_general_arithmetic": 0,
                "operator_positions": [-1] * MAX_OPS,
                "operator_types": [-1] * MAX_OPS,
                "result_abacus": [0] * OUT_WIDTH,
            }
        else:
            ctx.setdefault("operator_positions", [-1] * MAX_OPS)
            ctx.setdefault("operator_types", [-1] * MAX_OPS)
            ctx.setdefault("result_abacus", [0] * OUT_WIDTH)
        parsed_contexts.append(ctx)

    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.tensor(
            [c["is_general_arithmetic"] for c in parsed_contexts], dtype=torch.bool
        ),
        "input_positions": torch.tensor(
            [c["input_positions"] for c in parsed_contexts], dtype=torch.long
        ),
        "input_abacus": torch.tensor(
            [c["input_abacus"] for c in parsed_contexts], dtype=torch.long
        ),
        "prediction_positions": torch.tensor(
            [c["prediction_positions"] for c in parsed_contexts], dtype=torch.long
        ),
        "expression_ops": torch.tensor(
            [c["expression_ops"] for c in parsed_contexts], dtype=torch.long
        ),
        "num_operands": torch.tensor(
            [c["num_operands"] for c in parsed_contexts], dtype=torch.long
        ),
        "num_ops": torch.tensor(
            [c["num_ops"] for c in parsed_contexts], dtype=torch.long
        ),
        "operator_positions": torch.tensor(
            [c["operator_positions"] for c in parsed_contexts], dtype=torch.long
        ),
        "operator_types": torch.tensor(
            [c["operator_types"] for c in parsed_contexts], dtype=torch.long
        ),
        "result_abacus": torch.tensor(
            [c["result_abacus"] for c in parsed_contexts], dtype=torch.long
        ),
        "synth_op": torch.tensor(
            synth_ops if synth_ops is not None else [-1] * bs,
            dtype=torch.long,
        ),
        "synth_ops": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
    }
    return batch


def _build_synth_gen_batch(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch for word problems — no ground-truth metadata."""
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for seq in sequences:
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        mask_rows.append([0] * max_len)

    bs = len(examples)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.ones(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, OUT_WIDTH), dtype=torch.long),
        "synth_op": torch.full((bs,), -1, dtype=torch.long),
        "synth_ops": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    """Evaluate language model perplexity on held-out chunks."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start : start + EVAL_BATCH_SIZE]
        batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


def _eval_arith_batch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    parser: InferenceContextParser,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
    exact = 0
    digit_correct = 0
    digit_total = 0

    num_result_tokens = max(e["num_result_tokens"] for e in pending)
    sequences = []
    prompt_lengths = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))
        prompt_lengths.append(first_result)

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = _build_inference_batch(tokenizer, parser, sequences, prompt_lengths)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        pred_text = tokenizer.decode(generated[ri])
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[: len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))
        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        exact += int(cd == len(expected_digits))
        digit_correct += cd
        digit_total += len(expected_digits)

    return {"exact": exact, "digit_correct": digit_correct, "digit_total": digit_total}


@torch.no_grad()
def evaluate_arithmetic(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    templates: tuple,
    seed: int,
) -> dict[str, Any]:
    """Evaluate on regular arithmetic expressions."""
    model.eval()
    encoder = GeneralArithmeticEncoder(tokenizer)
    parser = InferenceContextParser(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        sample = encoder.build_sample(rng, templates=templates, training=False)
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_arith_batch(model, tokenizer, parser, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_arith_batch(model, tokenizer, parser, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _eval_synth_batch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    parser: InferenceContextParser | None,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a batch of word problems (or multi-op problems).

    For baseline models without operation_classifier, op classification metrics
    are all zero — this is correct behavior.
    """
    exact = 0
    digit_correct = 0
    digit_total = 0
    op_classify_correct = 0
    op_classify_total = 0
    per_op: dict[int, dict[str, int]] = {
        OP_ADD: {"exact": 0, "total": 0},
        OP_SUB: {"exact": 0, "total": 0},
        OP_MUL: {"exact": 0, "total": 0},
        OP_DIV: {"exact": 0, "total": 0},
    }

    num_result_tokens = max(e["num_result_tokens"] for e in pending)
    sequences = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = _build_synth_gen_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        pred_text = tokenizer.decode(generated[ri])
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[: len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))
        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        is_exact = int(cd == len(expected_digits))
        exact += is_exact
        digit_correct += cd
        digit_total += len(expected_digits)

        op = ex.get("synth_op", -1)
        if op in per_op:
            per_op[op]["total"] += 1
            per_op[op]["exact"] += is_exact

    return {
        "exact": exact,
        "digit_correct": digit_correct,
        "digit_total": digit_total,
        "op_classify_correct": op_classify_correct,
        "op_classify_total": op_classify_total,
        "per_op": per_op,
    }


@torch.no_grad()
def evaluate_word_problems(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    templates: list,
    seed: int,
) -> dict[str, Any]:
    """Evaluate word problem accuracy with per-operation breakdown."""
    model.eval()
    encoder = GeneralArithmeticEncoder(tokenizer)
    parser = InferenceContextParser(tokenizer)
    rng = random.Random(seed)

    exact = 0
    digit_correct = 0
    digit_total = 0
    op_classify_correct = 0
    op_classify_total = 0
    per_op: dict[int, dict[str, int]] = {
        OP_ADD: {"exact": 0, "total": 0},
        OP_SUB: {"exact": 0, "total": 0},
        OP_MUL: {"exact": 0, "total": 0},
        OP_DIV: {"exact": 0, "total": 0},
    }

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        sample = build_synthetic_sample(encoder, rng, templates=templates, training=False)
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_synth_batch(model, tokenizer, parser, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            op_classify_correct += r["op_classify_correct"]
            op_classify_total += r["op_classify_total"]
            for op in per_op:
                per_op[op]["exact"] += r["per_op"][op]["exact"]
                per_op[op]["total"] += r["per_op"][op]["total"]
            pending = []
    if pending:
        r = _eval_synth_batch(model, tokenizer, parser, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]
        op_classify_correct += r["op_classify_correct"]
        op_classify_total += r["op_classify_total"]
        for op in per_op:
            per_op[op]["exact"] += r["per_op"][op]["exact"]
            per_op[op]["total"] += r["per_op"][op]["total"]

    result = {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
        "op_accuracy": op_classify_correct / max(op_classify_total, 1),
    }
    for op, name in OP_NAMES.items():
        t = per_op[op]["total"]
        result[f"{name.lower()}_exact"] = per_op[op]["exact"] / max(t, 1) if t > 0 else 0.0
    return result


@torch.no_grad()
def evaluate_multi_op_word_problems(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    templates: list,
    seed: int,
) -> dict[str, Any]:
    """Evaluate multi-operand word problem accuracy."""
    model.eval()
    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(seed)

    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        sample = build_multi_op_synthetic_sample(encoder, rng, templates=templates, training=False)
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_synth_batch(model, tokenizer, None, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_synth_batch(model, tokenizer, None, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


@torch.no_grad()
def evaluate_asdiv(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    records: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    """Evaluate on ASDIV real word problems."""
    model.eval()
    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(seed)

    exact = 0
    digit_correct = 0
    digit_total = 0
    op_classify_correct = 0
    op_classify_total = 0
    per_op: dict[int, dict[str, int]] = {
        OP_ADD: {"exact": 0, "total": 0},
        OP_SUB: {"exact": 0, "total": 0},
        OP_MUL: {"exact": 0, "total": 0},
        OP_DIV: {"exact": 0, "total": 0},
    }
    attempted = 0
    skipped = 0

    shuffled = list(records)
    rng.shuffle(shuffled)

    pending: list[dict[str, Any]] = []
    for record in shuffled:
        if attempted >= num_examples:
            break
        sample = build_asdiv_sample(encoder, record, rng, training=False)
        if sample is None:
            skipped += 1
            continue
        attempted += 1
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_synth_batch(model, tokenizer, None, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            op_classify_correct += r["op_classify_correct"]
            op_classify_total += r["op_classify_total"]
            for op in per_op:
                per_op[op]["exact"] += r["per_op"][op]["exact"]
                per_op[op]["total"] += r["per_op"][op]["total"]
            pending = []
    if pending:
        r = _eval_synth_batch(model, tokenizer, None, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]
        op_classify_correct += r["op_classify_correct"]
        op_classify_total += r["op_classify_total"]
        for op in per_op:
            per_op[op]["exact"] += r["per_op"][op]["exact"]
            per_op[op]["total"] += r["per_op"][op]["total"]

    n = max(attempted, 1)
    result = {
        "exact_match": exact / n,
        "digit_accuracy": digit_correct / max(digit_total, 1),
        "op_accuracy": op_classify_correct / max(op_classify_total, 1),
        "attempted": attempted,
        "skipped": skipped,
    }
    for op, name in OP_NAMES.items():
        t = per_op[op]["total"]
        result[f"{name.lower()}_exact"] = per_op[op]["exact"] / max(t, 1) if t > 0 else 0.0
    return result
