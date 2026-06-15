"""
Word arithmetic training: teach the arithmetic model to solve synthetic template and word problems.

Loads phase2_best checkpoint, wraps in ArithmeticModel (adds OperationClassifier),
and trains on a mix of language, regular arithmetic, and synthetic templates. GPT-2 stays
frozen — only interface parameters are trained.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2TokenizerFast

from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    MODELS_ROOT,
    SEQ_LEN,
    DTYPE,
)
from embedded_programs.data.arithmetic import (
    ARITH_TRAIN_TEMPLATES,
    ARITH_NOVEL_TEMPLATES,
    GeneralArithmeticEncoder,
    InferenceContextParser,
    collate_general_arithmetic,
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
    collate_word_arithmetic,
    WordArithmeticBatchGenerator,
)
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    number_to_digits,
    digits_to_number,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT,
    ResultPositionPredictor,
    expression_detector_loss_detailed,
    result_predictor_loss_detailed,
)
from embedded_programs.compiled_models.arithmetic.arithmetic import compile_and_run
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

EVAL_BATCH_SIZE = 64
INPUT_POS_SIZE = MAX_OPERANDS * MAX_DIGITS_PER_OPERAND
RESULTS_DIR: Path
PLOT_EVERY: int = 100

OP_NAMES = {OP_ADD: 'ADD', OP_SUB: 'SUB', OP_MUL: 'MUL', OP_DIV: 'DIV'}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def focus_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch["program_mask"][:, :-1].bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def build_language_only_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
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
    tokenizer: GPT2TokenizerFast,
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
                "input_positions": [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
                "input_abacus": [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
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


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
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


@torch.no_grad()
def evaluate_arithmetic(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    templates: tuple,
    seed: int,
) -> dict[str, Any]:
    """Evaluate on regular arithmetic (forgetting check)."""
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


def _eval_arith_batch(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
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
            pred_digits = pred_digits[:len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))
        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        exact += int(cd == len(expected_digits))
        digit_correct += cd
        digit_total += len(expected_digits)

    return {"exact": exact, "digit_correct": digit_correct, "digit_total": digit_total}


@torch.no_grad()
def evaluate_synthetic(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    templates: list[tuple[int, str, str, str, str]],
    seed: int,
) -> dict[str, Any]:
    """Evaluate synthetic template accuracy with per-operation breakdown and op classification."""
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
def evaluate_multi_op_synthetic(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    templates: list[tuple[list[int], list[str]]],
    seed: int,
) -> dict[str, Any]:
    """Evaluate multi-op synthetic template accuracy."""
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
    tokenizer: GPT2TokenizerFast,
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


def _build_synth_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch for word problems — no ground-truth metadata.

    Only provides input_ids, attention_mask, and is_general_arithmetic=True.
    The encoder's ExpressionDetector + OperationClassifier find operands and ops
    from hidden states. The decoder's ResultPositionPredictor finds where to
    write the answer. No GT leaks into the inference path.
    """
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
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
        # No GT input_positions, expression_ops, prediction_positions, etc.
        # Encoder uses detector + classifier; decoder uses result predictor.
        "input_positions": torch.full((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), dtype=torch.long),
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


def _eval_synth_batch(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    parser: InferenceContextParser,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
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

    # Operation classification accuracy (check on last forward pass state)
    if hasattr(model, 'operation_classifier') and hasattr(model, 'state'):
        cls_hidden = model.state.classifier_hidden_states  # deeper layer for classifier
        early_hidden = model.state.early_hidden_states  # early layer for role detection
        if cls_hidden is None:
            cls_hidden = early_hidden  # fallback
        if cls_hidden is not None and early_hidden is not None:
            T = cls_hidden.shape[1]
            # Build attention mask matching hidden states shape
            attn = torch.zeros(len(pending), T, dtype=torch.bool, device=cls_hidden.device)
            for i, seq in enumerate(sequences):
                seq_len = min(len(seq), T)
                attn[i, :seq_len] = True
            wp_ops = [e.get("synth_op", -1) for e in pending]

            with torch.no_grad():
                role_logits, _, _ = model.encoder.expression_detector(early_hidden)
            pred_roles = role_logits.argmax(-1)
            non_digit_mask = (pred_roles != ROLE_DIGIT) & attn

            with torch.no_grad():
                cls_logits = model.operation_classifier(cls_hidden, non_digit_mask, multi_op=False)
            cls_preds = cls_logits.argmax(-1)

            for i, wp_op in enumerate(wp_ops):
                if wp_op >= 0:
                    op_classify_total += 1
                    if cls_preds[i].item() == wp_op:
                        op_classify_correct += 1

    for ri, ex in enumerate(pending):
        pred_text = tokenizer.decode(generated[ri])
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[:len(expected_digits)]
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


def train_phase1(
    model: ArithmeticHybridGPT2,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer: GPT2TokenizerFast,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    models_dir: Path,
) -> None:
    """Phase 1: Train GPT-2 on arithmetic text with LM loss + focus loss only."""
    total_steps = cfg.get("total_steps", 3000)
    batch_size = cfg.get("batch_size", 32)
    lr = cfg.get("lr", 5e-5)
    warmup_steps = cfg.get("warmup_steps", 200)
    eval_every = cfg.get("eval_every", 200)
    eval_examples = cfg.get("eval_examples", 32)
    arith_fraction = cfg.get("arith_fraction", 0.20)
    log_every = cfg.get("log_every", 100)

    batch_gen.set_synth_probability(0.0)
    batch_gen.set_multi_op_fraction(0.0)
    batch_gen.set_asdiv_fraction(0.0)

    model.to(device)
    # Freeze all GPT-2 except embedding layers and the encoder/decoder layers
    for p in model.parameters():
        p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Phase 1: {sum(p.numel() for p in trainable):,} trainable params")

    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup_steps, 1)))

    metrics_path = RESULTS_DIR / "phase1" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    model.train()
    best_exact = 0.0

    for step in range(1, total_steps + 1):
        batch = move_batch(batch_gen.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            loss = main_loss + 2.0 * foc

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        append_jsonl(metrics_path, {
            "step": step, "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()), "focus_loss": float(foc.item()),
        })

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(f"[P1 step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} foc={foc.item():.4f}")

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples, ARITH_TRAIN_TEMPLATES, seed=total_steps + step)
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples, ARITH_NOVEL_TEMPLATES, seed=total_steps + step + 1)
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(f"  [P1 EVAL] train={train_probe['exact_match']:.3f} novel={novel_probe['exact_match']:.3f} ppl={ppl:.2f}")

            append_jsonl(RESULTS_DIR / "phase1" / "eval_probe.jsonl", {
                "step": step,
                "arith_exact": train_probe["exact_match"],
                "arith_digit": train_probe["digit_accuracy"],
                "arith_novel_exact": novel_probe["exact_match"],
                "arith_novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            })

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase1_best.pt")
                print(f"  New P1 best: {best_exact:.3f}")

            plot_training_summary(RESULTS_DIR)
            model.train()

    # Skip saving phase1_final to conserve disk space — best checkpoint is sufficient
    pass


def train_phase2(
    model: ArithmeticHybridGPT2,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer: GPT2TokenizerFast,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    models_dir: Path,
) -> None:
    """Phase 2: Train encoder/decoder interface with scheduled sampling and boost."""
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 32)
    lm_lr = cfg.get("lm_lr", 5e-6)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 100)
    eval_every = cfg.get("eval_every", 200)
    eval_examples = cfg.get("eval_examples", 32)
    arith_fraction = cfg.get("arith_fraction", 0.50)
    max_detector_prob = cfg.get("max_detector_prob", 0.7)
    patience_steps = cfg.get("patience_steps")
    log_every = cfg.get("log_every", 50)
    boost_rampdown_start = cfg.get("boost_rampdown_start", 600)
    boost_rampdown_end = cfg.get("boost_rampdown_end", 1200)
    confidence_threshold = cfg.get("confidence_threshold", 0.8)

    batch_gen.set_synth_probability(0.0)
    batch_gen.set_multi_op_fraction(0.0)
    batch_gen.set_asdiv_fraction(0.0)

    model.to(device)
    # Freeze GPT-2 base, train interface only
    for p in model.model.parameters():
        p.requires_grad = False
    interface_params = model.interface_parameters()
    for p in interface_params:
        p.requires_grad = True
    base_params = model.base_parameters()
    for p in base_params:
        p.requires_grad = True

    optimizer = AdamW([
        {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
        {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
    ])

    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup_steps, 1)))

    metrics_path = RESULTS_DIR / "phase2" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    p2_patience = PatienceTracker(patience_steps, eval_every) if patience_steps else None

    model.set_confidence_threshold(confidence_threshold)
    model.train()
    best_exact = 0.0
    digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]

    print(f"\nPhase 2: interface={sum(p.numel() for p in interface_params):,} "
          f"base={sum(p.numel() for p in base_params):,}")

    for step in range(1, total_steps + 1):
        # Scheduled sampling: ramp detector_prob
        if step <= warmup_steps:
            det_prob = 0.0
        else:
            ramp = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            det_prob = min(ramp * max_detector_prob, max_detector_prob)
        model.encoder.detector_prob = det_prob
        model.decoder_module.detector_prob = det_prob

        # Boost rampdown
        if step < boost_rampdown_start:
            model.set_boost_fraction(1.0)
            model.set_boost_rampdown(1.0)
        elif step >= boost_rampdown_end:
            model.set_boost_fraction(0.0)
            model.set_boost_rampdown(0.0)
        else:
            ramp = (step - boost_rampdown_start) / max(boost_rampdown_end - boost_rampdown_start, 1)
            model.set_boost_rampdown(1.0 - ramp)

        batch = move_batch(batch_gen.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            enc_sup = model.encoder.encoder_supervision_loss(batch)
            det_loss = model.encoder.detector_loss(batch)
            rp_loss = model.decoder_module.result_pred_loss(batch)
            loss = main_loss + 2.0 * foc + 2.0 * enc_sup + det_loss + rp_loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        append_jsonl(metrics_path, {
            "step": step, "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()), "focus_loss": float(foc.item()),
            "enc_sup": float(enc_sup.item()), "det_loss": float(det_loss.item()),
            "rp_loss": float(rp_loss.item()),
            "det_prob": det_prob,
        })

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(f"[P2 step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} "
                  f"foc={foc.item():.4f} enc={enc_sup.item():.4f} det={det_loss.item():.4f} "
                  f"rp={rp_loss.item():.4f} det_prob={det_prob:.3f}")

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples, ARITH_TRAIN_TEMPLATES, seed=total_steps + step)
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples, ARITH_NOVEL_TEMPLATES, seed=total_steps + step + 1)
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(f"  [P2 EVAL] train={train_probe['exact_match']:.3f} novel={novel_probe['exact_match']:.3f} ppl={ppl:.2f}")

            append_jsonl(RESULTS_DIR / "phase2" / "eval_probe.jsonl", {
                "step": step,
                "arith_exact": train_probe["exact_match"],
                "arith_digit": train_probe["digit_accuracy"],
                "arith_novel_exact": novel_probe["exact_match"],
                "arith_novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            })

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase2_best.pt")
                print(f"  New P2 best: {best_exact:.3f}")

            if p2_patience is not None:
                p2_patience.update(step, exact_match=train_probe["exact_match"])
                if p2_patience.should_stop():
                    print(f"  Phase 2 patience early stop at step {step}")
                    break

            if train_probe["exact_match"] >= 1.0 and novel_probe["exact_match"] >= 1.0:
                print(f"  P2 converged at step {step}")
                break

            plot_training_summary(RESULTS_DIR)
            model.train()

    # Skip saving phase2_final to conserve disk space — best checkpoint is sufficient
    pass


def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_arithmetic.yaml")
    parser.add_argument("--skip-phase1", action="store_true", help="Skip phase 1")
    parser.add_argument("--skip-phase2", action="store_true", help="Skip phase 2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 2026)
    eval_cfg = cfg.get("eval", {})
    inline_eval_examples = eval_cfg.get("num_examples", 8)
    final_eval_examples = eval_cfg.get("final_num_examples", 256)
    PLOT_EVERY = cfg.get("plot_every", 100)
    log_every = cfg.get("log_every", 50)
    setup_environment()
    set_global_seed(seed)

    RESULTS_DIR = timestamped_results_dir("gpt2_arithmetic")
    setup_log_tee(RESULTS_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50000)
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    early_layer = cfg.get("early_layer", 4)
    late_layer = cfg.get("late_layer", 10)
    classifier_layer = cfg.get("classifier_layer", 6)
    print(f"Encoder layer: {early_layer}, Decoder layer: {late_layer}, Classifier layer: {classifier_layer}")

    models_dir = MODELS_ROOT / "gpt2_arithmetic"
    models_dir.mkdir(parents=True, exist_ok=True)

    base_model = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)

    # Phase 1: LM + focus on arithmetic text
    if "phase1" in cfg and not args.skip_phase1:
        print("\n" + "=" * 70)
        print("PHASE 1: LM training on arithmetic text")
        print("=" * 70)
        batch_gen_p1 = WordArithmeticBatchGenerator(
            tokenizer, lang_train, cfg["phase1"].get("arith_fraction", 0.20), 0.0, seed + 100,
        )
        train_phase1(base_model, batch_gen_p1, device, tokenizer, lang_val,
                     cfg["phase1"], seed, models_dir)
    elif args.skip_phase1:
        ckpt = models_dir / "phase1_best.pt"
        if ckpt.exists():
            print(f"Skipping phase 1, loading {ckpt}")
            base_model.load_checkpoint(ckpt)

    # Phase 2: Encoder/decoder interface training
    if "phase2" in cfg and not args.skip_phase2:
        print("\n" + "=" * 70)
        print("PHASE 2: Interface training with scheduled sampling")
        print("=" * 70)
        batch_gen_p2 = WordArithmeticBatchGenerator(
            tokenizer, lang_train, cfg["phase2"].get("arith_fraction", 0.50), 0.0, seed + 200,
        )
        train_phase2(base_model, batch_gen_p2, device, tokenizer, lang_val,
                     cfg["phase2"], seed, models_dir)
        # Clean up phase1 checkpoint to save disk space
        p1_ckpt = models_dir / "phase1_best.pt"
        if p1_ckpt.exists():
            p1_ckpt.unlink()
            print(f"Removed {p1_ckpt} to save disk space")
    elif args.skip_phase2:
        ckpt = models_dir / "phase2_best.pt"
        if not ckpt.exists():
            ckpt = models_dir / "phase2_final.pt"
        if ckpt.exists():
            print(f"Skipping phase 2, loading {ckpt}")
            base_model.load_checkpoint(ckpt)
    else:
        # No phase2 in config, try loading existing checkpoint
        ckpt = models_dir / "phase2_best.pt"
        if not ckpt.exists():
            ckpt = models_dir / "phase2_final.pt"
        if ckpt.exists():
            print(f"Loading phase2 checkpoint: {ckpt}")
            base_model.load_checkpoint(ckpt)

    # Phase 3: Synthetic template training with operation classifier
    model = ArithmeticModel(base_model, classifier_layer=classifier_layer).to(device)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    # Clean up phase2 checkpoint — phase3 model includes full base model state
    p2_ckpt = models_dir / "phase2_best.pt"
    if p2_ckpt.exists():
        p2_ckpt.unlink()
        print(f"Removed {p2_ckpt} to save disk space")

    # Freeze GPT-2 base, train only interface + operation classifier
    p3 = cfg["phase3"]
    interface_params = model.interface_parameters()
    weight_decay = p3.get("weight_decay", 0.01)
    optimizer = AdamW([
        {"params": interface_params, "lr": p3["interface_lr"], "weight_decay": weight_decay},
    ])

    warmup = p3["warmup_steps"]
    total = p3["total_steps"]
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup, 1)))

    batch_gen = WordArithmeticBatchGenerator(
        tokenizer, lang_train, p3["arith_fraction"], p3["synth_fraction"], seed + 2000,
    )
    target_wp_prob = batch_gen.synth_probability  # save before curriculum zeroes it

    lm_head_weight = model.model.lm_head.weight
    digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]

    curriculum = p3.get("curriculum", {})
    arith_3op_from = curriculum.get("arith_3op_from", 0)
    arith_4op_from = curriculum.get("arith_4op_from", 0)
    arith_6op_from = curriculum.get("arith_6op_from", 0)
    arith_full_from = curriculum.get("arith_full_from", 0)
    synth_ramp_start = curriculum.get("synth_ramp_start", 0)
    synth_ramp_end = curriculum.get("synth_ramp_end", 500)
    multi_op_from = curriculum.get("multi_op_from", 0)
    multi_op_ramp_steps = curriculum.get("multi_op_ramp_steps", 500)
    asdiv_from = curriculum.get("asdiv_from", 0)
    asdiv_ramp_steps = curriculum.get("asdiv_ramp_steps", 500)

    # Load ASDIV records if curriculum uses them
    if asdiv_from > 0:
        asdiv_records = load_word_problem_records("train", datasets=["asdiv", "gsm8k"])
        print(f"  Loaded {len(asdiv_records)} ASDIV train records")
    else:
        asdiv_records = []
    asdiv_val_records = load_word_problem_records("validation", datasets=["asdiv", "gsm8k"])
    print(f"  Loaded {len(asdiv_val_records)} ASDIV val records")

    boost_rampdown_start = p3.get("boost_rampdown_start", 0)
    boost_rampdown_end = p3.get("boost_rampdown_end", 0)
    confidence_threshold = p3.get("confidence_threshold", 0.8)
    detector_anneal_steps = p3.get("detector_anneal_steps", 0)
    op_classifier_weight = p3.get("op_classifier_weight", 1.0)
    model.set_boost_fraction(0.0)
    model.set_boost_rampdown(0.0)
    model.set_confidence_threshold(confidence_threshold)

    patience: PatienceTracker | None = None
    if p3.get("patience_steps") is not None:
        patience = PatienceTracker(p3["patience_steps"], p3["eval_every"])

    print("\n" + "=" * 70)
    print("SYNTHETIC TEMPLATE TRAINING")
    print("=" * 70)
    print(f"  Steps: {total}, Batch size: {p3['batch_size']}")
    print(f"  Arith fraction: {p3['arith_fraction']}, WP fraction: {p3['synth_fraction']}")
    print(f"  Curriculum: WP ramp {synth_ramp_start}-{synth_ramp_end}, "
          f"multi-op from {multi_op_from}")

    best_path = MODELS_ROOT / "gpt2_word_arithmetic" / "best.pt"
    final_path = MODELS_ROOT / "gpt2_word_arithmetic" / "final.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    model.train()
    best_acc = 0.0

    for step in range(1, total + 1):
        # Boost: keep off (already trained in phase2)
        if boost_rampdown_end > 0:
            if step < boost_rampdown_start:
                boost_rampdown = 1.0
            elif step < boost_rampdown_end:
                boost_rampdown = 1.0 - (step - boost_rampdown_start) / (boost_rampdown_end - boost_rampdown_start)
            else:
                boost_rampdown = 0.0
            model.set_boost_rampdown(boost_rampdown)
        else:
            boost_rampdown = 0.0

        dec_loss_weight = 2.0 * boost_rampdown
        detector_prob = min(1.0, step / max(detector_anneal_steps, 1)) if detector_anneal_steps > 0 else 1.0
        model.encoder.detector_prob = detector_prob
        model.decoder_module.detector_prob = detector_prob

        # Curriculum: smooth operand count ramp + WP ramp + multi-op + ASDIV
        # All 4 ops from the start
        batch_gen.set_ops_allowed(None)

        # Arithmetic operand count: ramp from 2 → 3 → 4 → 6 → 20
        if arith_full_from > 0 and step >= arith_full_from:
            batch_gen.set_max_operands(20)
        elif arith_6op_from > 0 and step >= arith_6op_from:
            batch_gen.set_max_operands(6)
        elif arith_4op_from > 0 and step >= arith_4op_from:
            batch_gen.set_max_operands(4)
        elif arith_3op_from > 0 and step >= arith_3op_from:
            batch_gen.set_max_operands(3)
        else:
            batch_gen.set_max_operands(2)

        # WP probability ramp
        if synth_ramp_start > 0 and step < synth_ramp_start:
            batch_gen.set_synth_probability(0.0)
        elif synth_ramp_end > synth_ramp_start and step < synth_ramp_end:
            ramp = (step - synth_ramp_start) / max(synth_ramp_end - synth_ramp_start, 1)
            batch_gen.set_synth_probability(ramp * target_wp_prob)
        else:
            batch_gen.set_synth_probability(target_wp_prob)

        # Multi-op WP (3-operand word problems)
        if multi_op_from > 0 and step >= multi_op_from:
            ramp = min(1.0, (step - multi_op_from) / max(multi_op_ramp_steps, 1))
            batch_gen.set_multi_op_fraction(0.3 * ramp)
        else:
            batch_gen.set_multi_op_fraction(0.0)

        # ASDIV real word problems
        if asdiv_from > 0 and step >= asdiv_from and asdiv_records:
            if not batch_gen.asdiv_records:
                batch_gen.set_asdiv_records(asdiv_records)
            ramp = min(1.0, (step - asdiv_from) / max(asdiv_ramp_steps, 1))
            batch_gen.set_asdiv_fraction(0.3 * ramp)
        else:
            batch_gen.set_asdiv_fraction(0.0)

        batch = batch_gen.next_batch(p3["batch_size"])
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)

        lm_loss = outputs.loss
        foc = focus_loss(outputs.logits, batch)
        enc_loss = model.encoder.encoder_supervision_loss(batch)
        dec_loss = model.decoder_module.decoder_supervision_loss(lm_head_weight, digit_token_ids)
        det_loss = model.encoder.detector_loss(batch)
        rp_loss = model.decoder_module.result_pred_loss(batch)
        op_cls_loss = model.op_classifier_loss(batch)

        loss = (lm_loss + foc + 2.0 * enc_loss + dec_loss_weight * dec_loss
                + 1.0 * det_loss + 1.0 * rp_loss + op_classifier_weight * op_cls_loss)

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % log_every == 0 or step == 1:
            print(
                f"[Step {step}/{total}] loss={loss.item():.4f} "
                f"lm={lm_loss.item():.3f} foc={foc.item():.3f} "
                f"enc={enc_loss.item():.3f} dec={dec_loss.item():.3f} "
                f"det={det_loss.item():.3f} rp={rp_loss.item():.3f} "
                f"op_cls={op_cls_loss.item():.3f}",
                flush=True,
            )

        # Detailed probes
        probe_record: dict[str, float] = {}
        if step % 50 == 0:
            with torch.no_grad():
                if model.state.early_hidden_states is not None:
                    det_detail = expression_detector_loss_detailed(
                        model.encoder.expression_detector, model.state.early_hidden_states, batch
                    )
                    for k, v in det_detail.items():
                        probe_record[k] = float(v.item())
                if model.state.late_hidden_states is not None:
                    rp_detail = result_predictor_loss_detailed(
                        model.decoder_module.result_predictor, model.state.late_hidden_states, batch
                    )
                    for k, v in rp_detail.items():
                        probe_record[k] = float(v.item())

        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(lm_loss.item()),
            "focus_loss": float(foc.item()),
            "enc_loss": float(enc_loss.item()),
            "dec_loss": float(dec_loss.item()),
            "det_loss": float(det_loss.item()),
            "rp_loss": float(rp_loss.item()),
            "op_cls_loss": float(op_cls_loss.item()),
            **probe_record,
        }
        append_jsonl(RESULTS_DIR / "train_metrics.jsonl", record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % p3["eval_every"] == 0 or step == total:
            synth_train = evaluate_synthetic(
                model, tokenizer, device, inline_eval_examples,
                SYNTH_TRAIN_TEMPLATES, seed=5555,
            )
            synth_novel = evaluate_synthetic(
                model, tokenizer, device, inline_eval_examples,
                SYNTH_NOVEL_TEMPLATES, seed=5556,
            )
            arith = evaluate_arithmetic(
                model, tokenizer, device, inline_eval_examples,
                ARITH_TRAIN_TEMPLATES, seed=9999,
            )

            # Multi-op evaluation (only after multi-op curriculum starts)
            multi_op_train_exact = 0.0
            multi_op_novel_exact = 0.0
            if multi_op_from > 0 and step >= multi_op_from:
                mop_train = evaluate_multi_op_synthetic(
                    model, tokenizer, device, inline_eval_examples,
                    SYNTH_MULTI_TRAIN_TEMPLATES, seed=5557,
                )
                mop_novel = evaluate_multi_op_synthetic(
                    model, tokenizer, device, inline_eval_examples,
                    SYNTH_MULTI_NOVEL_TEMPLATES, seed=5558,
                )
                multi_op_train_exact = mop_train["exact_match"]
                multi_op_novel_exact = mop_novel["exact_match"]

            # ASDIV val evaluation
            asdiv_val_exact = 0.0
            asdiv_val_op_acc = 0.0
            asdiv_val_attempted = 0
            if asdiv_from > 0 and step >= asdiv_from and asdiv_val_records:
                asdiv_val = evaluate_asdiv(
                    model, tokenizer, device, inline_eval_examples,
                    asdiv_val_records, seed=6000 + step,
                )
                asdiv_val_exact = asdiv_val["exact_match"]
                asdiv_val_op_acc = asdiv_val["op_accuracy"]
                asdiv_val_attempted = asdiv_val["attempted"]

            print(
                f"  Step {step}: "
                f"synth_train={synth_train['exact_match']:.3f} "
                f"synth_novel={synth_novel['exact_match']:.3f} "
                f"arith={arith['exact_match']:.3f} "
                f"op_acc={synth_train['op_accuracy']:.3f} "
                f"det_prob={detector_prob:.3f}",
            )
            if multi_op_from > 0 and step >= multi_op_from:
                print(f"    multi_op: train={multi_op_train_exact:.3f} novel={multi_op_novel_exact:.3f}")
            if asdiv_from > 0 and step >= asdiv_from and asdiv_val_records:
                print(f"    asdiv_val: exact={asdiv_val_exact:.3f} op_acc={asdiv_val_op_acc:.3f} ({asdiv_val_attempted} attempted)")
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                if k in synth_train:
                    print(f"    {name}: train={synth_train[k]:.3f} novel={synth_novel.get(k, 0):.3f}")

            eval_record = {
                    "step": step,
                    "synth_train": synth_train["exact_match"],
                    "synth_train_digit": synth_train["digit_accuracy"],
                    "synth_novel": synth_novel["exact_match"],
                    "synth_novel_digit": synth_novel["digit_accuracy"],
                    "arith_exact": arith["exact_match"],
                    "arith_digit": arith["digit_accuracy"],
                    "op_accuracy": synth_train["op_accuracy"],
                    "multi_op_train": multi_op_train_exact,
                    "multi_op_novel": multi_op_novel_exact,
                    "wp_val": asdiv_val_exact,
                    "wp_val_op_acc": asdiv_val_op_acc,
                    "wp_val_attempted": asdiv_val_attempted,
            }
            # Per-op breakdown
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                if k in synth_train:
                    eval_record[f"synth_train_{name}"] = synth_train[k]
                if k in synth_novel:
                    eval_record[f"synth_novel_{name}"] = synth_novel[k]
            append_jsonl(RESULTS_DIR / "eval_probe.jsonl", eval_record)

            if patience is not None:
                patience.update(
                    step,
                    exact_match=synth_novel["exact_match"],
                    digit_accuracy=synth_novel["digit_accuracy"],
                )
                if patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    break

            combined = synth_novel["exact_match"]
            if combined > best_acc:
                best_acc = combined
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(best_path)
                print(f"  New best: synth_novel={best_acc:.3f}, saved to {best_path}")

            all_perfect = (synth_train["exact_match"] >= 1.0 and synth_novel["exact_match"] >= 1.0
                    and arith["exact_match"] >= 1.0)
            if all_perfect and multi_op_from > 0 and step >= multi_op_from:
                # Also require multi-op convergence
                if multi_op_train_exact >= 0.95 and multi_op_novel_exact >= 0.95:
                    print("  100% on all metrics including multi-op. Stopping early.")
                    break
            elif all_perfect and multi_op_from == 0:
                print("  100% on all metrics. Stopping early.")
                break

            plot_training_summary(RESULTS_DIR)
            model.train()

    # Save final
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(final_path)

    # Final evaluation
    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)

    ppl = evaluate_perplexity(model, lang_val[:256], device)
    print(f"Perplexity: {ppl:.2f}")

    for label, templates, s in [
        ("synth_train", SYNTH_TRAIN_TEMPLATES, 7777),
        ("synth_novel", SYNTH_NOVEL_TEMPLATES, 8888),
    ]:
        r = evaluate_synthetic(model, tokenizer, device, final_eval_examples, templates, seed=s)
        print(f"{label}: exact={r['exact_match']:.3f} digit={r['digit_accuracy']:.3f} op_acc={r['op_accuracy']:.3f}")
        for name in ['add', 'sub', 'mul', 'div']:
            k = f"{name}_exact"
            if k in r:
                print(f"  {name}: {r[k]:.3f}")

    arith = evaluate_arithmetic(
        model, tokenizer, device, final_eval_examples, ARITH_TRAIN_TEMPLATES, seed=6666,
    )
    print(f"arith_train: exact={arith['exact_match']:.3f} digit={arith['digit_accuracy']:.3f}")

    arith_novel = evaluate_arithmetic(
        model, tokenizer, device, final_eval_examples, ARITH_NOVEL_TEMPLATES, seed=6667,
    )
    print(f"arith_novel: exact={arith_novel['exact_match']:.3f} digit={arith_novel['digit_accuracy']:.3f}")

    # Multi-op final eval
    for label, templates, s in [
        ("multi_op_train", SYNTH_MULTI_TRAIN_TEMPLATES, 7779),
        ("multi_op_novel", SYNTH_MULTI_NOVEL_TEMPLATES, 7780),
    ]:
        r = evaluate_multi_op_synthetic(model, tokenizer, device, final_eval_examples, templates, seed=s)
        print(f"{label}: exact={r['exact_match']:.3f} digit={r['digit_accuracy']:.3f}")

    # Per-dataset word problem final eval
    wp_results = {}
    for ds in ["asdiv", "gsm8k"]:
        for split, s in [("validation", 9001), ("test", 9002)]:
            records = load_word_problem_records(split, datasets=[ds])
            r = evaluate_asdiv(model, tokenizer, device, final_eval_examples, records, seed=s)
            print(f"{ds}_{split}: exact={r['exact_match']:.3f} digit={r['digit_accuracy']:.3f} op_acc={r['op_accuracy']:.3f} ({r['attempted']} attempted, {r['skipped']} skipped)")
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                if k in r:
                    print(f"  {name}: {r[k]:.3f}")
            wp_results[f"{ds}_{split}"] = r
    wp_test_avg = sum(wp_results[f"{ds}_test"]["exact_match"] for ds in ["asdiv", "gsm8k"]) / 2
    print(f"wp_test_avg: exact={wp_test_avg:.3f}")

    results = {
        "perplexity": ppl,
        "steps": step,
        "best_synth_train": best_acc,
        "asdiv_test": wp_results.get("asdiv_test", {}),
        "gsm8k_test": wp_results.get("gsm8k_test", {}),
        "wp_test_avg": wp_test_avg,
    }
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
