"""Train Spirit-20 addition + Kinematics in a single hybrid GPT-2 model.

5-phase curriculum:
  Phase 1: Baseline GPT-2 on addition + kin + language (no programs)
  Phase 2: Addition program + router (arith gate)
  Phase 3: Kinematics program + router (kin gate)
  Phase 4: Joint training with both programs + router
  Phase 5: Combined questions (both sub-problems in one sequence)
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

from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS
from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    SEQ_LEN,
    DTYPE,
    MODELS_ROOT,
    TRAIN_TEMPLATES as ARITH_TRAIN_TEMPLATES,
    NOVEL_TEMPLATES as ARITH_NOVEL_TEMPLATES,
)
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.combined import CombinedEncoder, INPUT_POS_SIZE
from embedded_programs.data.kinematics import (
    KinematicsDataEncoder,
    OUT_WIDTH as KIN_OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    ALL_EQ_TYPES,
    EQ_NAMES,
    EQ_SINGLE_V,
    TRAIN_TEMPLATES as KIN_TRAIN_TEMPLATES,
    NOVEL_TEMPLATES as KIN_NOVEL_TEMPLATES,
)
from embedded_programs.data.language import (
    load_or_prepare_language_chunks,
    LanguageBatchSource,
)
from embedded_programs.models.addition.addition_kinematics_model import (
    AdditionKinematicsHybridGPT2LM,
)
from embedded_programs.models.addition.encoder_router import encoder_router_loss
from embedded_programs.compiled_models.kinematics.kinematics_program import number_to_digits
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.storage import init_run_artifacts, setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

EVAL_BATCH_SIZE = 64
LAYER_INDEX = 6

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()


# ---------------------------------------------------------------------------
# Sample conversion helpers
# ---------------------------------------------------------------------------

def arith_sample_to_combined(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_ids": sample["input_ids"],
        "attention_mask": sample["attention_mask"],
        "labels": sample["labels"],
        "program_mask": sample["program_mask"],
        "operand_a_positions": sample["operand_a_positions"],
        "operand_b_positions": sample["operand_b_positions"],
        "operand_a_abacus": sample["operand_a_abacus"],
        "operand_b_abacus": sample["operand_b_abacus"],
        "prediction_positions_arith": sample["prediction_positions"],
        "result_positions_arith": sample["result_positions"],
        "result_token_ids_arith": sample["result_token_ids"],
        "num_result_tokens_arith": sample["num_result_tokens"],
        "result_digits": sample["result_digits"],
        "result_abacus": sample["result_abacus"],
        "a": sample["a"],
        "b": sample["b"],
        "result": sample["result"],
        "width": sample["width"],
        "input_positions": [-1] * INPUT_POS_SIZE,
        "input_abacus": [0] * INPUT_POS_SIZE,
        "prediction_positions_kin": [-1] * KIN_OUT_WIDTH,
        "result_positions_kin": [-1] * KIN_OUT_WIDTH,
        "result_token_ids_kin": [-1] * KIN_OUT_WIDTH,
        "num_result_tokens_kin": 0,
        "output_digits": [-1] * KIN_OUT_WIDTH,
        "equation_type": -1,
        "input_vals": [-1] * MAX_INPUT_GROUPS,
        "output_val": -1,
    }


def kin_sample_to_combined(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_ids": sample["input_ids"],
        "attention_mask": sample["attention_mask"],
        "labels": sample["labels"],
        "program_mask": sample["program_mask"],
        "operand_a_positions": [-1] * 10,
        "operand_b_positions": [-1] * 10,
        "operand_a_abacus": [0] * 10,
        "operand_b_abacus": [0] * 10,
        "prediction_positions_arith": [-1] * OUTPUT_DIGITS,
        "result_positions_arith": [-1] * OUTPUT_DIGITS,
        "result_token_ids_arith": [-1] * OUTPUT_DIGITS,
        "num_result_tokens_arith": 0,
        "result_digits": [-1] * OUTPUT_DIGITS,
        "result_abacus": [0] * OUTPUT_DIGITS,
        "a": -1,
        "b": -1,
        "result": -1,
        "width": 10,
        "input_positions": sample["input_positions"],
        "input_abacus": sample["input_abacus"],
        "prediction_positions_kin": sample["prediction_positions"],
        "result_positions_kin": sample["result_positions"],
        "result_token_ids_kin": sample["result_token_ids"],
        "num_result_tokens_kin": sample["num_result_tokens"],
        "output_digits": sample["output_digits"],
        "equation_type": sample["equation_type"],
        "input_vals": sample["input_vals"],
        "output_val": sample["output_val"],
    }


def language_to_combined(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * SEQ_LEN,
        "operand_a_positions": [-1] * 10,
        "operand_b_positions": [-1] * 10,
        "operand_a_abacus": [0] * 10,
        "operand_b_abacus": [0] * 10,
        "prediction_positions_arith": [-1] * OUTPUT_DIGITS,
        "result_positions_arith": [-1] * OUTPUT_DIGITS,
        "result_token_ids_arith": [-1] * OUTPUT_DIGITS,
        "num_result_tokens_arith": 0,
        "result_digits": [-1] * OUTPUT_DIGITS,
        "result_abacus": [0] * OUTPUT_DIGITS,
        "a": -1,
        "b": -1,
        "result": -1,
        "width": 10,
        "input_positions": [-1] * INPUT_POS_SIZE,
        "input_abacus": [0] * INPUT_POS_SIZE,
        "prediction_positions_kin": [-1] * KIN_OUT_WIDTH,
        "result_positions_kin": [-1] * KIN_OUT_WIDTH,
        "result_token_ids_kin": [-1] * KIN_OUT_WIDTH,
        "num_result_tokens_kin": 0,
        "output_digits": [-1] * KIN_OUT_WIDTH,
        "equation_type": -1,
        "input_vals": [-1] * MAX_INPUT_GROUPS,
        "output_val": -1,
    }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def collate_addition_kinematics(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    for key in (
        "operand_a_positions", "operand_b_positions",
        "operand_a_abacus", "operand_b_abacus",
        "prediction_positions_arith", "result_positions_arith", "result_token_ids_arith",
    ):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["num_result_tokens_arith"] = torch.tensor([e["num_result_tokens_arith"] for e in examples], dtype=torch.long)
    batch["result_digits"] = torch.tensor([e["result_digits"] for e in examples], dtype=torch.long)
    batch["result_abacus"] = torch.tensor([e["result_abacus"] for e in examples], dtype=torch.long)
    batch["a"] = torch.tensor([e["a"] for e in examples], dtype=torch.long)
    batch["b"] = torch.tensor([e["b"] for e in examples], dtype=torch.long)
    batch["result"] = torch.tensor([e["result"] for e in examples], dtype=torch.long)
    batch["width"] = torch.tensor([e["width"] for e in examples], dtype=torch.long)
    for key in (
        "input_positions", "input_abacus",
        "prediction_positions_kin", "result_positions_kin", "result_token_ids_kin",
    ):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["num_result_tokens_kin"] = torch.tensor([e["num_result_tokens_kin"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["equation_type"] = torch.tensor([e["equation_type"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["output_val"] = torch.tensor([e["output_val"] for e in examples], dtype=torch.long)
    return batch


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Batch generators
# ---------------------------------------------------------------------------

class AdditionKinematicsBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        arith_fraction: float,
        kin_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.arith_encoder = AdditionEncoder(tokenizer)
        self.kin_encoder = KinematicsDataEncoder(tokenizer)

        arith_probe = [
            int(sum(self.arith_encoder.build_sample(random.Random(seed + i), ARITH_TRAIN_TEMPLATES)["attention_mask"]))
            for i in range(64)
        ]
        avg_arith = int(np.mean(arith_probe))
        kin_probe = [
            int(sum(self.kin_encoder.build_sample(random.Random(seed + 100 + i))["attention_mask"]))
            for i in range(64)
        ]
        avg_kin = int(np.mean(kin_probe))

        total_task_frac = arith_fraction + kin_fraction
        avg_task = (avg_arith * arith_fraction + avg_kin * kin_fraction) / max(total_task_frac, 1e-9)
        numerator = total_task_frac * SEQ_LEN
        denominator = avg_task + total_task_frac * (SEQ_LEN - avg_task)
        task_prob = max(0.0, min(1.0, numerator / denominator))

        total = arith_fraction + kin_fraction
        self.arith_prob = task_prob * (arith_fraction / max(total, 1e-9))
        self.kin_prob = task_prob * (kin_fraction / max(total, 1e-9))

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            r = self.rng.random()
            if r < self.arith_prob:
                sample = self.arith_encoder.build_sample(self.rng, ARITH_TRAIN_TEMPLATES, training=True)
                examples.append(arith_sample_to_combined(sample))
            elif r < self.arith_prob + self.kin_prob:
                sample = self.kin_encoder.build_sample(self.rng, training=True)
                examples.append(kin_sample_to_combined(sample))
            else:
                examples.append(language_to_combined(self.language_source.next_chunk()))
        return collate_addition_kinematics(examples)


class CombinedBatchGenerator:
    """Mixes combined questions, single-task questions, and language."""

    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        combined_fraction: float,
        arith_fraction: float,
        kin_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.arith_encoder = AdditionEncoder(tokenizer)
        self.kin_encoder = KinematicsDataEncoder(tokenizer)
        self.combined_encoder = CombinedEncoder(tokenizer)

        total_task = combined_fraction + arith_fraction + kin_fraction
        self.combined_prob = combined_fraction / max(total_task + (1.0 - total_task), 1e-9)
        self.arith_prob = arith_fraction / max(total_task + (1.0 - total_task), 1e-9)
        self.kin_prob = kin_fraction / max(total_task + (1.0 - total_task), 1e-9)

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            r = self.rng.random()
            if r < self.combined_prob:
                sample = self.combined_encoder.build_sample(self.rng, training=True)
                examples.append(sample)
            elif r < self.combined_prob + self.arith_prob:
                sample = self.arith_encoder.build_sample(self.rng, ARITH_TRAIN_TEMPLATES, training=True)
                examples.append(arith_sample_to_combined(sample))
            elif r < self.combined_prob + self.arith_prob + self.kin_prob:
                sample = self.kin_encoder.build_sample(self.rng, training=True)
                examples.append(kin_sample_to_combined(sample))
            else:
                examples.append(language_to_combined(self.language_source.next_chunk()))
        return collate_addition_kinematics(examples)


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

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


def hybrid_param_groups(model: AdditionKinematicsHybridGPT2LM):
    interface_markers = (
        "spirit20.digit_classifier",
        "spirit20.decoder",
        "spirit20.logit_scale",
        "spirit20.abacus",
        "kinematics.digit_classifier",
        "kinematics.decoder",
        "kinematics.logit_scale",
        "kinematics.abacus",
        "router.",
        "encoder_router.",
    )
    interface_params, base_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(m in name for m in interface_markers):
            interface_params.append(p)
        else:
            base_params.append(p)
    return interface_params, base_params


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def build_language_only_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    bs = input_ids.shape[0]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "operand_a_positions": torch.full((bs, 10), -1, dtype=torch.long),
        "operand_b_positions": torch.full((bs, 10), -1, dtype=torch.long),
        "operand_a_abacus": torch.zeros((bs, 10), dtype=torch.long),
        "operand_b_abacus": torch.zeros((bs, 10), dtype=torch.long),
        "prediction_positions_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_boost_positions_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_boost_token_ids_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "prediction_positions_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "result_boost_positions_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "result_boost_token_ids_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "equation_type": torch.full((bs,), -1, dtype=torch.long),
    }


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


def _build_arith_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)

    bs = len(examples)
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "operand_a_positions": torch.tensor([e["operand_a_positions"] for e in examples], dtype=torch.long),
        "operand_b_positions": torch.tensor([e["operand_b_positions"] for e in examples], dtype=torch.long),
        "operand_a_abacus": torch.tensor([e["operand_a_abacus"] for e in examples], dtype=torch.long),
        "operand_b_abacus": torch.tensor([e["operand_b_abacus"] for e in examples], dtype=torch.long),
        "prediction_positions_arith": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "result_boost_positions_arith": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "result_boost_token_ids_arith": torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "prediction_positions_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "result_boost_positions_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "result_boost_token_ids_kin": torch.full((bs, KIN_OUT_WIDTH), -1, dtype=torch.long),
        "equation_type": torch.full((bs,), -1, dtype=torch.long),
    }
    return batch


@torch.no_grad()
def evaluate_arithmetic(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    templates: tuple,
    seed: int,
    width: int = 10,
) -> dict[str, Any]:
    model.eval()
    if isinstance(model, AdditionKinematicsHybridGPT2LM) and model._digit_token_ids is None:
        model.set_digit_token_ids(
            [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
        )
    encoder = AdditionEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(encoder.build_sample(rng, templates, width=width, training=False))
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_arith_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_arith_batch(model, tokenizer, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _eval_arith_batch(model, tokenizer, device, pending):
    exact = 0
    digit_correct = 0
    digit_total = 0

    num_result_tokens = pending[0]["num_result_tokens"]
    sequences = [
        e["input_ids"][:next(p for p in e["result_positions"] if p >= 0)]
        for e in pending
    ]
    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = _build_arith_gen_batch(tokenizer, pending, sequences)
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
        expected_digits = [d for d in ex["result_digits"] if d >= 0]
        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[: len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))
        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        exact += int(cd == len(expected_digits))
        digit_correct += cd
        digit_total += len(expected_digits)

    return {"exact": exact, "digit_correct": digit_correct, "digit_total": digit_total}


def _build_kin_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)

    bs = len(examples)
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "operand_a_positions": torch.full((bs, 10), -1, dtype=torch.long),
        "operand_b_positions": torch.full((bs, 10), -1, dtype=torch.long),
        "operand_a_abacus": torch.zeros((bs, 10), dtype=torch.long),
        "operand_b_abacus": torch.zeros((bs, 10), dtype=torch.long),
        "prediction_positions_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_boost_positions_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_boost_token_ids_arith": torch.full((bs, OUTPUT_DIGITS), -1, dtype=torch.long),
        "input_positions": torch.tensor([e["input_positions"] for e in examples], dtype=torch.long),
        "input_abacus": torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long),
        "prediction_positions_kin": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "result_boost_positions_kin": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "result_boost_token_ids_kin": torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long),
        "equation_type": torch.tensor([e["equation_type"] for e in examples], dtype=torch.long),
        "input_vals": torch.tensor([e["input_vals"] for e in examples], dtype=torch.long),
        "output_val": torch.tensor([e["output_val"] for e in examples], dtype=torch.long),
    }
    return batch


@torch.no_grad()
def evaluate_kinematics(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    eq_type: int,
    seed: int,
    templates: dict | None = None,
) -> dict[str, Any]:
    model.eval()
    if isinstance(model, AdditionKinematicsHybridGPT2LM) and model._digit_token_ids is None:
        model.set_digit_token_ids(
            [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
        )

    encoder = KinematicsDataEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(encoder.build_sample(rng, eq_type=eq_type, templates=templates, training=False))
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_kin_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_kin_batch(model, tokenizer, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _eval_kin_batch(model, tokenizer, device, pending):
    exact = 0
    digit_correct = 0
    digit_total = 0

    num_result_tokens = pending[0]["num_result_tokens"]
    sequences = [
        e["input_ids"][:next(p for p in e["result_positions"] if p >= 0)]
        for e in pending
    ]
    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = _build_kin_gen_batch(tokenizer, pending, sequences)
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
def evaluate_combined(
    model: AdditionKinematicsHybridGPT2LM,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate combined questions: check both sub-answers in a single sequence."""
    model.eval()
    if model._digit_token_ids is None:
        model.set_digit_token_ids(
            [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
        )
    encoder = CombinedEncoder(tokenizer)
    rng = random.Random(seed)
    arith_exact = 0
    kin_exact = 0
    both_exact = 0

    for _ in range(num_examples):
        sample = encoder.build_sample(rng, training=False)
        # Feed the full sequence through the model
        examples = [sample]
        batch = collate_addition_kinematics(examples)
        batch["result_boost_positions_arith"] = batch["prediction_positions_arith"]
        batch["result_boost_token_ids_arith"] = batch["result_token_ids_arith"]
        batch["result_boost_positions_kin"] = batch["prediction_positions_kin"]
        batch["result_boost_token_ids_kin"] = batch["result_token_ids_kin"]
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        logits = outputs.logits.detach().float().cpu()

        # Check arithmetic sub-answer
        arith_ok = True
        for j in range(batch["prediction_positions_arith"].size(1)):
            pos = int(batch["prediction_positions_arith"][0, j].item())
            if pos < 0:
                continue
            pred_tid = int(torch.argmax(logits[0, pos]).item())
            expected_tid = int(batch["result_token_ids_arith"][0, j].item())
            if expected_tid >= 0 and pred_tid != expected_tid:
                arith_ok = False
                break

        # Check kinematics sub-answer
        kin_ok = True
        for j in range(batch["prediction_positions_kin"].size(1)):
            pos = int(batch["prediction_positions_kin"][0, j].item())
            if pos < 0:
                continue
            pred_tid = int(torch.argmax(logits[0, pos]).item())
            expected_tid = int(batch["result_token_ids_kin"][0, j].item())
            if expected_tid >= 0 and pred_tid != expected_tid:
                kin_ok = False
                break

        arith_exact += int(arith_ok)
        kin_exact += int(kin_ok)
        both_exact += int(arith_ok and kin_ok)

    n = max(num_examples, 1)
    return {
        "arith_exact": arith_exact / n,
        "kin_exact": kin_exact / n,
        "both_exact": both_exact / n,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_phase(
    model: AdditionKinematicsHybridGPT2LM,
    generator,
    device: torch.device,
    tokenizer: GPT2TokenizerFast,
    val_chunks: torch.Tensor,
    total_steps: int,
    batch_size: int,
    lm_lr: float,
    interface_lr: float | None,
    warmup_steps: int,
    eval_every: int,
    phase_name: str,
    hybrid: bool,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
    eval_examples: int = 8,
):
    model.to(device)
    if hybrid:
        iface_params, base_params = hybrid_param_groups(model)
        trainable = base_params + iface_params
        optimizer = AdamW(
            [
                {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
                {"params": iface_params, "lr": interface_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable, lr=lm_lr, betas=(0.9, 0.999),
            weight_decay=0.01, fused=torch.cuda.is_available(),
        )
        iface_params = []

    def schedule(step):
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    digit_token_ids: list[int] = []
    if hybrid:
        for d in range(10):
            digit_token_ids.append(tokenizer.encode(f" {d}", add_special_tokens=False)[0])
        model.set_digit_token_ids(digit_token_ids)

    metrics_path = RESULTS_DIR / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    for step in range(1, total_steps + 1):
        model.train()
        batch = move_batch(generator.next_batch(batch_size), device)
        batch["result_boost_positions_arith"] = batch["prediction_positions_arith"]
        batch["result_boost_token_ids_arith"] = batch["result_token_ids_arith"]
        batch["result_boost_positions_kin"] = batch["prediction_positions_kin"]
        batch["result_boost_token_ids_kin"] = batch["result_token_ids_kin"]
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc_loss = torch.tensor(0.0, device=device)
            enc_loss = torch.tensor(0.0, device=device)
            dec_loss = torch.tensor(0.0, device=device)
            rtr_loss = torch.tensor(0.0, device=device)
            enc_rtr_loss = torch.tensor(0.0, device=device)
            if hybrid:
                foc_loss = focus_loss(outputs.logits, batch)
                enc_loss = (
                    model.spirit20.encoder_supervision_loss(batch)
                    + model.kinematics.encoder_supervision_loss(batch)
                )
                lm_head_w = model.model.lm_head.weight
                dec_loss = (
                    model.spirit20.decoder_supervision_loss(lm_head_w, digit_token_ids)
                    + model.kinematics.decoder_supervision_loss(lm_head_w, digit_token_ids)
                )
                gates = model.wrapper.last_gates
                rtr_loss = model.router_loss(gates, batch)
                # Encoder router loss
                enc_rtr_out = model.wrapper.last_encoder_router_outputs
                if enc_rtr_out is not None:
                    enc_rtr_loss = encoder_router_loss(
                        enc_rtr_out[0], enc_rtr_out[1], enc_rtr_out[2], batch
                    )
            loss = main_loss + foc_loss + 2.0 * enc_loss + 2.0 * dec_loss + rtr_loss + enc_rtr_loss

        if hybrid:
            iface_only = torch.tensor(0.0, device=device)
            if foc_loss.requires_grad:
                iface_only = iface_only + foc_loss
            if enc_loss.requires_grad:
                iface_only = iface_only + 2.0 * enc_loss
            if dec_loss.requires_grad:
                iface_only = iface_only + 2.0 * dec_loss
            if rtr_loss.requires_grad:
                iface_only = iface_only + rtr_loss
            if enc_rtr_loss.requires_grad:
                iface_only = iface_only + enc_rtr_loss
            retain = bool(iface_only.requires_grad)
            main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=retain, allow_unused=True)
            for p, g in zip(trainable, main_grads):
                p.grad = g
            if iface_only.requires_grad:
                iface_grads = torch.autograd.grad(iface_only, iface_params, allow_unused=True)
                for p, g in zip(iface_params, iface_grads):
                    if g is None:
                        continue
                    if p.grad is None:
                        p.grad = g
                    else:
                        p.grad.add_(g)
        else:
            loss.backward()

        optimizer.step()
        scheduler.step()

        lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()),
            "focus_loss": float(foc_loss.item()),
            "enc_loss": float(enc_loss.item()),
            "dec_loss": float(dec_loss.item()),
            "router_loss": float(rtr_loss.item()),
            "enc_router_loss": float(enc_rtr_loss.item()),
            "lr": float(lrs[0]),
        }
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)
        if step % log_every == 0 or step == 1:
            digit_info = ""
            if hybrid and model.spirit20.last_output_digits:
                nc, nt = 0, 0
                for bi, digits in model.spirit20.last_output_digits.items():
                    a_val = int(batch["a"][bi].item())
                    b_val = int(batch["b"][bi].item())
                    w = int(batch["width"][bi].item())
                    expected = [int(c) for c in f"{a_val + b_val:0{w + 1}d}"]
                    actual_reversed = list(reversed(digits))
                    nc += sum(int(e == a) for e, a in zip(expected, actual_reversed))
                    nt += len(expected)
                if nt > 0:
                    digit_info += f" arith_acc={nc}/{nt}"
            if hybrid and model.kinematics.last_output_digits:
                nc, nt = 0, 0
                for bi, digits in model.kinematics.last_output_digits.items():
                    out_true = int(batch["output_val"][bi].item())
                    if out_true < 0:
                        continue
                    expected = number_to_digits(out_true, KIN_OUT_WIDTH)
                    nc += sum(int(e == a) for e, a in zip(expected, digits))
                    nt += len(expected)
                if nt > 0:
                    digit_info += f" kin_acc={nc}/{nt}"
            # Router gate stats
            router_info = ""
            if hybrid and model.wrapper.last_gates is not None:
                g = model.wrapper.last_gates.detach()
                router_info = f" gate_arith={g[:,:,0].mean():.3f} gate_kin={g[:,:,1].mean():.3f}"
            # Encoder router accuracy
            enc_rtr_info = ""
            if hybrid and model.wrapper.last_encoder_router_outputs is not None:
                r_logits, p_logits, e_logits = model.wrapper.last_encoder_router_outputs
                with torch.no_grad():
                    # Role accuracy: % of tokens with correct role
                    B_er, T_er, _ = r_logits.shape
                    role_preds = r_logits.argmax(-1)  # (B, T)
                    # Build role targets for this batch
                    role_tgt = torch.zeros(B_er, T_er, dtype=torch.long, device=r_logits.device)
                    op_a_er = batch.get("operand_a_positions")
                    op_b_er = batch.get("operand_b_positions")
                    inp_er = batch.get("input_positions")
                    if op_a_er is not None:
                        for bi_er in range(B_er):
                            for j_er in range(op_a_er.size(1)):
                                p_er = int(op_a_er[bi_er, j_er].item())
                                if 0 <= p_er < T_er:
                                    role_tgt[bi_er, p_er] = 1
                    if op_b_er is not None:
                        for bi_er in range(B_er):
                            for j_er in range(op_b_er.size(1)):
                                p_er = int(op_b_er[bi_er, j_er].item())
                                if 0 <= p_er < T_er:
                                    role_tgt[bi_er, p_er] = 2
                    if inp_er is not None:
                        from embedded_programs.models.addition.encoder_router import (
                            ROLE_KIN_GROUP_0, NUM_ROLES, MAX_INPUT_GROUPS as _MIG, MAX_DIGITS_PER_GROUP as _MDG,
                        )
                        for bi_er in range(B_er):
                            for gi_er in range(_MIG):
                                rid = ROLE_KIN_GROUP_0 + gi_er
                                if rid >= NUM_ROLES:
                                    break
                                start_er = gi_er * _MDG
                                for j_er in range(_MDG):
                                    idx_er = start_er + j_er
                                    if idx_er < inp_er.size(1):
                                        p_er = int(inp_er[bi_er, idx_er].item())
                                        if 0 <= p_er < T_er:
                                            role_tgt[bi_er, p_er] = rid
                    role_correct = (role_preds == role_tgt).float().mean().item()
                    enc_rtr_info = f" enc_rtr_role_acc={role_correct:.3f}"
            print(
                f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"foc={record['focus_loss']:.4f} enc={record['enc_loss']:.4f} dec={record['dec_loss']:.4f} "
                f"rtr={record['router_loss']:.4f} ertr={record['enc_router_loss']:.4f}"
                f"{digit_info}{router_info}{enc_rtr_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            arith_probe = evaluate_arithmetic(
                model, tokenizer, device, num_examples=eval_examples,
                templates=ARITH_TRAIN_TEMPLATES, seed=total_steps + step,
            )
            kin_probe = evaluate_kinematics(
                model, tokenizer, device, num_examples=eval_examples,
                eq_type=EQ_SINGLE_V, seed=total_steps + step + 1000,
            )
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            print(
                f"  [EVAL step {step}] arith_exact={arith_probe['exact_match']:.3f} "
                f"kin_exact={kin_probe['exact_match']:.3f} ppl={ppl:.2f}",
                flush=True,
            )
            append_jsonl(
                RESULTS_DIR / phase_name / "eval_probe.jsonl",
                {
                    "step": step,
                    "arith_exact_match": arith_probe["exact_match"],
                    "arith_digit_accuracy": arith_probe["digit_accuracy"],
                    "kin_exact_match": kin_probe["exact_match"],
                    "kin_digit_accuracy": kin_probe["digit_accuracy"],
                    "ppl": ppl,
                },
            )
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(
                    step,
                    arith_exact_match=arith_probe["exact_match"],
                    kin_exact_match=kin_probe["exact_match"],
                )
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    break
            plot_training_summary(RESULTS_DIR)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train GPT-2 + addition + kinematics hybrid.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_addition_kinematics.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    p4 = cfg.get("phase4", {})
    p5 = cfg.get("phase5", {})
    eval_cfg = cfg.get("eval", {})
    inline_eval_examples = eval_cfg.get("num_examples", 8)
    final_eval_examples = eval_cfg.get("final_num_examples", 256)

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    tokenizer = load_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    RESULTS_DIR = timestamped_results_dir("gpt2_addition_kinematics")
    setup_log_tee(RESULTS_DIR)
    models_dir = MODELS_ROOT / "gpt2_addition_kinematics"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading language data...")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    # ---------------------------------------------------------------
    # Phase 1: Baseline GPT-2 on addition + kinematics + language
    # ---------------------------------------------------------------
    phase1_ckpt = models_dir / "phase1_baseline.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline GPT-2 on addition + kinematics + language ===")
        baseline = AdditionKinematicsHybridGPT2LM(layer_index=LAYER_INDEX)
        gen1 = AdditionKinematicsBatchGenerator(
            tokenizer, lang_train,
            arith_fraction=p1.get("arith_fraction", 0.15),
            kin_fraction=p1.get("kin_fraction", 0.15),
            seed=seed + 11,
        )
        train_phase(
            model=baseline, generator=gen1, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p1.get("total_steps", 5000),
            batch_size=p1.get("batch_size", 32),
            lm_lr=p1.get("lm_lr", 5e-5),
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 500),
            eval_every=p1.get("eval_every", 1000),
            phase_name="phase1", hybrid=False,
            patience_steps=p1.get("patience_steps"),
            log_every=cfg.get("log_every", 100),
            eval_examples=inline_eval_examples,
        )
        phase1_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gpt2_state_dict": baseline.model.state_dict()}, phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    # ---------------------------------------------------------------
    # Phase 2: Addition program + router (arith gate)
    # ---------------------------------------------------------------
    phase2_ckpt = models_dir / "phase2_addition.pt"
    if not phase2_ckpt.exists():
        print("\n=== Phase 2: Addition program + router (arith gate) ===")
        hybrid = AdditionKinematicsHybridGPT2LM(layer_index=LAYER_INDEX)
        hybrid.load_baseline_checkpoint(phase1_ckpt)
        gen2 = AdditionKinematicsBatchGenerator(
            tokenizer, lang_train,
            arith_fraction=p2.get("arith_fraction", 0.5),
            kin_fraction=p2.get("kin_fraction", 0.0),
            seed=seed + 22,
        )
        train_phase(
            model=hybrid, generator=gen2, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p2.get("total_steps", 5000),
            batch_size=p2.get("batch_size", 32),
            lm_lr=p2.get("lm_lr", 1e-5),
            interface_lr=p2.get("interface_lr", 1e-3),
            warmup_steps=p2.get("warmup_steps", 300),
            eval_every=p2.get("eval_every", 1000),
            phase_name="phase2", hybrid=True,
            patience_steps=p2.get("patience_steps"),
            checkpoint_path=phase2_ckpt,
            log_every=cfg.get("log_every", 100),
            eval_examples=inline_eval_examples,
        )
        hybrid.save_checkpoint(phase2_ckpt)
        print(f"  Phase 2 checkpoint saved to {phase2_ckpt}")
    else:
        print(f"\n=== Phase 2 checkpoint found at {phase2_ckpt}, skipping ===")

    # ---------------------------------------------------------------
    # Phase 3: Kinematics program + router (kin gate)
    # ---------------------------------------------------------------
    phase3_ckpt = models_dir / "phase3_kinematics.pt"
    if not phase3_ckpt.exists():
        print("\n=== Phase 3: Kinematics program + router (kin gate) ===")
        hybrid = AdditionKinematicsHybridGPT2LM(layer_index=LAYER_INDEX)
        hybrid.load_checkpoint(phase2_ckpt)
        gen3 = AdditionKinematicsBatchGenerator(
            tokenizer, lang_train,
            arith_fraction=p3.get("arith_fraction", 0.0),
            kin_fraction=p3.get("kin_fraction", 0.5),
            seed=seed + 33,
        )
        train_phase(
            model=hybrid, generator=gen3, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p3.get("total_steps", 5000),
            batch_size=p3.get("batch_size", 32),
            lm_lr=p3.get("lm_lr", 1e-5),
            interface_lr=p3.get("interface_lr", 1e-3),
            warmup_steps=p3.get("warmup_steps", 300),
            eval_every=p3.get("eval_every", 1000),
            phase_name="phase3", hybrid=True,
            patience_steps=p3.get("patience_steps"),
            checkpoint_path=phase3_ckpt,
            log_every=cfg.get("log_every", 100),
            eval_examples=inline_eval_examples,
        )
        hybrid.save_checkpoint(phase3_ckpt)
        print(f"  Phase 3 checkpoint saved to {phase3_ckpt}")
    else:
        print(f"\n=== Phase 3 checkpoint found at {phase3_ckpt}, skipping ===")

    # ---------------------------------------------------------------
    # Phase 4: Joint training with both programs
    # ---------------------------------------------------------------
    phase4_ckpt = models_dir / "phase4_joint.pt"
    if not phase4_ckpt.exists():
        print("\n=== Phase 4: Joint training with both programs ===")
        hybrid = AdditionKinematicsHybridGPT2LM(layer_index=LAYER_INDEX)
        hybrid.load_checkpoint(phase3_ckpt)
        gen4 = AdditionKinematicsBatchGenerator(
            tokenizer, lang_train,
            arith_fraction=p4.get("arith_fraction", 0.25),
            kin_fraction=p4.get("kin_fraction", 0.25),
            seed=seed + 44,
        )
        train_phase(
            model=hybrid, generator=gen4, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p4.get("total_steps", 10000),
            batch_size=p4.get("batch_size", 32),
            lm_lr=p4.get("lm_lr", 1e-5),
            interface_lr=p4.get("interface_lr", 1e-3),
            warmup_steps=p4.get("warmup_steps", 500),
            eval_every=p4.get("eval_every", 1000),
            phase_name="phase4", hybrid=True,
            patience_steps=p4.get("patience_steps"),
            checkpoint_path=phase4_ckpt,
            log_every=cfg.get("log_every", 100),
            eval_examples=inline_eval_examples,
        )
        hybrid.save_checkpoint(phase4_ckpt)
        print(f"  Phase 4 checkpoint saved to {phase4_ckpt}")
    else:
        print(f"\n=== Phase 4 checkpoint found at {phase4_ckpt}, skipping ===")

    # ---------------------------------------------------------------
    # Phase 5: Combined questions
    # ---------------------------------------------------------------
    print("\n=== Phase 5: Combined questions ===")
    hybrid = AdditionKinematicsHybridGPT2LM(layer_index=LAYER_INDEX)
    hybrid.load_checkpoint(phase4_ckpt)

    gen5 = CombinedBatchGenerator(
        tokenizer, lang_train,
        combined_fraction=p5.get("combined_fraction", 0.25),
        arith_fraction=p5.get("arith_fraction", 0.15),
        kin_fraction=p5.get("kin_fraction", 0.15),
        seed=seed + 55,
    )
    train_phase(
        model=hybrid, generator=gen5, device=device,
        tokenizer=tokenizer, val_chunks=lang_val,
        total_steps=p5.get("total_steps", 5000),
        batch_size=p5.get("batch_size", 32),
        lm_lr=p5.get("lm_lr", 5e-6),
        interface_lr=p5.get("interface_lr", 5e-4),
        warmup_steps=p5.get("warmup_steps", 300),
        eval_every=p5.get("eval_every", 1000),
        phase_name="phase5", hybrid=True,
        patience_steps=p5.get("patience_steps"),
        checkpoint_path=models_dir / "phase5_combined_final.pt",
        log_every=cfg.get("log_every", 100),
        eval_examples=inline_eval_examples,
    )

    phase5_ckpt = models_dir / "phase5_combined_final.pt"
    hybrid.save_checkpoint(phase5_ckpt)

    # ---------------------------------------------------------------
    # Final Evaluation
    # ---------------------------------------------------------------
    print("\n=== Final Evaluation ===")
    hybrid.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )

    print(f"\n  --- Arithmetic ({final_eval_examples} examples) ---")
    for label, tpls in [("train", ARITH_TRAIN_TEMPLATES), ("novel", ARITH_NOVEL_TEMPLATES)]:
        r = evaluate_arithmetic(hybrid, tokenizer, device, final_eval_examples, tpls, 2026 + 500)
        print(f"  arith ({label}): exact={r['exact_match']:.3f} digit_acc={r['digit_accuracy']:.3f}")

    print(f"\n  --- Kinematics ({final_eval_examples} examples) ---")
    for eq_type in ALL_EQ_TYPES:
        for label, tpls in [("train", KIN_TRAIN_TEMPLATES), ("novel", KIN_NOVEL_TEMPLATES)]:
            r = evaluate_kinematics(hybrid, tokenizer, device, final_eval_examples, eq_type, 2026 + 600 + eq_type, tpls)
            print(f"  {EQ_NAMES[eq_type]} ({label}): exact={r['exact_match']:.3f} digit_acc={r['digit_accuracy']:.3f}")

    print(f"\n  --- Combined ({final_eval_examples} examples) ---")
    combined_r = evaluate_combined(hybrid, tokenizer, device, final_eval_examples, 2026 + 900)
    print(f"  combined: arith={combined_r['arith_exact']:.3f} kin={combined_r['kin_exact']:.3f} both={combined_r['both_exact']:.3f}")

    ppl_after = evaluate_perplexity(hybrid, lang_val, device)
    print(f"\n  Final perplexity: {ppl_after:.2f}")

    results: dict[str, Any] = {"perplexity": ppl_after}
    for label, tpls in [("train", ARITH_TRAIN_TEMPLATES), ("novel", ARITH_NOVEL_TEMPLATES)]:
        results[f"arith_{label}"] = evaluate_arithmetic(hybrid, tokenizer, device, final_eval_examples, tpls, 2026 + 700)
    for eq_type in ALL_EQ_TYPES:
        results[EQ_NAMES[eq_type]] = evaluate_kinematics(hybrid, tokenizer, device, final_eval_examples, eq_type, 2026 + 800 + eq_type)
    results["combined"] = combined_r
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()
