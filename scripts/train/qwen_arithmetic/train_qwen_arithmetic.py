"""Train Qwen3-0.6B + two-layer arithmetic program (encoder + decoder).

Architecture:
  QwenArithmeticLM splices a QwenArithmeticEncoder into an early Qwen layer
  (layer 5) and a QwenArithmeticDecoder into a late layer (layer 25).  The encoder
  reads operand digits and runs the symbolic arithmetic engine; the decoder uses
  cross-attention to inject per-position digit information into logit space after
  RMSNorm.  Layers 0-4 are frozen, layers 6-24 frozen, layers 5, 25, lm_head trained.

4-phase curriculum:
  Phase 1: Base LLM arithmetic pre-training (no solver connected).
           Trains the raw Qwen on arithmetic text with standard LM loss + focus
           loss so it learns digit patterns before the solver is attached.
  Phase 2: Base arithmetic training with scheduled sampling.
           Loss = main + focus + enc_sup + detector + result_pred + dec_residual.
           Detector_prob ramps from 0 -> max_detector_prob over training.
  Phase 3: Synthetic template training with OperationClassifier.
           Wraps in QwenArithmeticModel, freezes backbone, trains interface
           + op_classifier only.  Full curriculum with multi-op and ASDIV.
  Phase 4: ASDIV real word problem fine-tuning.

Config: scripts/train/configs/train_qwen_arithmetic.yaml
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from transformers import AutoModelForCausalLM

from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    MODELS_ROOT,
    SEQ_LEN,
    DTYPE,
    QWEN_MODEL_NAME,
    QWEN_DIM,
    ENCODER_SUP_WEIGHT,
    DECODER_SUP_WEIGHT,
    DETECTOR_SUP_WEIGHT,
    ARITHMETIC_FOCUS_WEIGHT,
)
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
    WordArithmeticBatchGenerator,
)
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.models.arithmetic.qwen_arithmetic_base_model import QwenArithmeticLM
from embedded_programs.models.arithmetic.qwen_arithmetic_model import QwenArithmeticModel
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    number_to_digits,
    digits_to_number,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT,
    expression_detector_loss_detailed,
    result_predictor_loss_detailed,
)
from embedded_programs.runtime import load_qwen_tokenizer, set_global_seed, setup_environment
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import arithmetic_focus_loss, append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

EVAL_BATCH_SIZE = 32
INPUT_POS_SIZE = MAX_OPERANDS * MAX_DIGITS_PER_OPERAND
RESULTS_DIR: Path
PLOT_EVERY: int = 100

OP_NAMES = {OP_ADD: 'ADD', OP_SUB: 'SUB', OP_MUL: 'MUL', OP_DIV: 'DIV'}


class PlainQwenWrapper(nn.Module):
    """Thin wrapper around AutoModelForCausalLM (Qwen) that accepts the batch-dict interface.

    Used in phase 1 to train the base LLM on arithmetic text without the solver.
    Exposes .eval()/.train() and forward(batch) -> namedtuple-like with .logits, .loss.
    """

    def __init__(self):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME, attn_implementation="sdpa"
        )
        self.model.config.use_cache = False

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def freeze_for_phase1(self, encoder_layer: int, decoder_layer: int) -> None:
        """Freeze all except the encoder/decoder layers, lm_head, and final norm.

        Matches the layers that phase 2 will train so the LLM learns arithmetic
        representations at the same positions where the solver will later attach.
        """
        self.model.model.embed_tokens.requires_grad_(False)
        for i, layer in enumerate(self.model.model.layers):
            if i not in (encoder_layer, decoder_layer):
                layer.requires_grad_(False)
        # lm_head and model.norm remain trainable

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"qwen_state_dict": self.model.state_dict()}, path)

    @staticmethod
    def load_into_arithmetic_lm(
        ckpt_path: Path, encoder_layer: int, decoder_layer: int,
    ) -> "QwenArithmeticLM":
        """Create a QwenArithmeticLM and load phase-1 base weights into it."""
        model = QwenArithmeticLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # Phase-1 saved raw Qwen state; load into the wrapped .model
        model.model.load_state_dict(ckpt["qwen_state_dict"], strict=False)
        print(f"Loaded phase-1 base weights from {ckpt_path} into QwenArithmeticLM")
        return model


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


def _build_synth_gen_batch(
    tokenizer,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch for word problems -- no ground-truth metadata."""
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
    tokenizer,
    parser: InferenceContextParser,
    sequences: list[list[int]],
    prompt_lengths: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Build batch using parsed metadata from token sequences (no ground truth)."""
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
        "synth_op": torch.full((bs,), -1, dtype=torch.long),
        "synth_ops": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
    }
    return batch


# -- Evaluation functions -----------------------------------------------------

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
    tokenizer,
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
    tokenizer,
    parser: InferenceContextParser,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
    exact = 0
    digit_correct = 0
    digit_total = 0

    num_result_digits = max(e["num_result_tokens"] for e in pending)
    # Compute tokens per digit for this tokenizer
    tokens_per_digit = len(tokenizer.encode(" 0", add_special_tokens=False))
    num_gen_tokens = num_result_digits * tokens_per_digit
    sequences = []
    prompt_lengths = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))
        prompt_lengths.append(first_result)

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_gen_tokens):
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
    tokenizer,
    device: torch.device,
    num_examples: int,
    templates: list[tuple[int, str, str, str, str]],
    seed: int,
) -> dict[str, Any]:
    """Evaluate synthetic template accuracy with per-operation breakdown and op classification."""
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

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        sample = build_synthetic_sample(encoder, rng, templates=templates, training=False)
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_synth_batch(model, tokenizer, device, pending)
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
        r = _eval_synth_batch(model, tokenizer, device, pending)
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
    tokenizer,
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
            r = _eval_synth_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_synth_batch(model, tokenizer, device, pending)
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
    tokenizer,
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
            r = _eval_synth_batch(model, tokenizer, device, pending)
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
        r = _eval_synth_batch(model, tokenizer, device, pending)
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


def _eval_synth_batch(
    model: nn.Module,
    tokenizer,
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

    num_result_digits = max(e["num_result_tokens"] for e in pending)
    tokens_per_digit = len(tokenizer.encode(" 0", add_special_tokens=False))
    num_gen_tokens = num_result_digits * tokens_per_digit
    sequences = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_gen_tokens):
        batch = _build_synth_gen_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    # Operation classification accuracy
    if hasattr(model, 'operation_classifier') and hasattr(model, 'state'):
        cls_hidden = model.state.classifier_hidden_states
        early_hidden = model.state.early_hidden_states
        if cls_hidden is None:
            cls_hidden = early_hidden
        if cls_hidden is not None and early_hidden is not None:
            T = cls_hidden.shape[1]
            attn = torch.zeros(len(pending), T, dtype=torch.bool, device=cls_hidden.device)
            for i, seq in enumerate(sequences):
                seq_len = min(len(seq), T)
                attn[i, :seq_len] = True
            wp_ops = [e.get("synth_op", -1) for e in pending]

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                role_logits, _, _ = model.encoder.expression_detector(early_hidden)
                pred_roles = role_logits.argmax(-1)
                non_digit_mask = (pred_roles != ROLE_DIGIT) & attn
                cls_logits = model.operation_classifier(cls_hidden, non_digit_mask, multi_op=True)
            cls_preds = cls_logits[:, 0, :].argmax(-1)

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


# -- Phase 1: Base LLM arithmetic pre-training (no solver) -------------------

def train_phase1(
    model: PlainQwenWrapper,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    models_dir: Path,
) -> None:
    """Train the base Qwen on arithmetic text using standard LM loss only."""
    total_steps = cfg.get("total_steps", 3000)
    batch_size = cfg.get("batch_size", 16)
    lr = cfg.get("lr", 1e-5)
    warmup_steps = cfg.get("warmup_steps", 200)
    eval_every = cfg.get("eval_every", 300)
    grad_accum = cfg.get("grad_accum", 4)
    eval_examples = cfg.get("eval_examples", 16)
    patience_steps = cfg.get("patience_steps")
    log_every = cfg.get("log_every", 100)

    model.to(device)
    model.model.model.gradient_checkpointing_enable()

    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_count = sum(p.numel() for p in trainable)
    print(f"Phase 1 trainable: {trainable_count:,}  frozen: {frozen_count:,}")

    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.999),
                      fused=torch.cuda.is_available())

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    metrics_path = RESULTS_DIR / "phase1" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    p1_patience: PatienceTracker | None = None
    if patience_steps is not None:
        p1_patience = PatienceTracker(patience_steps, eval_every)

    # No synthetic templates, no multi-op in phase 1
    batch_gen.set_synth_probability(0.0)
    batch_gen.set_multi_op_fraction(0.0)
    batch_gen.set_asdiv_fraction(0.0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    best_exact = 0.0

    for step in range(1, total_steps + 1):
        batch = move_batch(batch_gen.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            loss = main_loss + ARITHMETIC_FOCUS_WEIGHT * foc

        (loss / grad_accum).backward()

        if step % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lm_loss": float(main_loss.detach().item()),
            "focus_loss": float(foc.detach().item()),
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(
                f"[P1 step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} "
                f"foc={foc.item():.4f}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_TRAIN_TEMPLATES, seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_NOVEL_TEMPLATES, seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [P1 EVAL step {step}] "
                f"synth_train={train_probe['exact_match']:.3f} "
                f"synth_train_digit={train_probe['digit_accuracy']:.3f} "
                f"synth_novel={novel_probe['exact_match']:.3f} "
                f"synth_novel_digit={novel_probe['digit_accuracy']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            eval_record = {
                "step": step,
                "synth_train": train_probe["exact_match"],
                "synth_train_digit": train_probe["digit_accuracy"],
                "synth_novel": novel_probe["exact_match"],
                "synth_novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            }
            append_jsonl(RESULTS_DIR / "phase1" / "eval_probe.jsonl", eval_record)

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase1_best.pt")
                print(f"  New best: synth_train={best_exact:.3f}")

            if p1_patience is not None:
                p1_patience.update(step, exact_match=train_probe["exact_match"])
                if p1_patience.should_stop():
                    print(f"  Phase 1 patience early stop at step {step}")
                    model.save_checkpoint(models_dir / f"phase1_step{step}.pt")
                    model.model.model.gradient_checkpointing_disable()
                    return

            plot_training_summary(RESULTS_DIR)
            model.train()

    model.model.model.gradient_checkpointing_disable()


# -- Phase 2: Base arithmetic training ----------------------------------------

def train_phase2(
    model: QwenArithmeticLM,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int],
    models_dir: Path,
) -> int:
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 16)
    lm_lr = cfg.get("lm_lr", 1e-5)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 300)
    eval_every = cfg.get("eval_every", 300)
    grad_accum = cfg.get("grad_accum", 4)
    eval_examples = cfg.get("eval_examples", 16)
    max_detector_prob = cfg.get("max_detector_prob", 0.7)
    patience_steps = cfg.get("patience_steps")
    log_every = cfg.get("log_every", 100)

    boost_max = cfg.get("boost_max", 20.0)
    boost_rampdown_start = cfg.get("boost_rampdown_start", 1500)
    boost_rampdown_end = cfg.get("boost_rampdown_end", 3000)

    model.to(device)
    model.model.model.gradient_checkpointing_enable()
    model.freeze_middle_layers()

    interface_params, llm_params = model.trainable_parameter_groups()
    print(f"Interface params: {sum(p.numel() for p in interface_params):,}")
    print(f"LLM params: {sum(p.numel() for p in llm_params):,}")
    print(f"Frozen params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")

    for i, layer in enumerate(model.model.model.layers):
        has_grad = any(p.requires_grad for p in layer.parameters())
        tag = "TRAIN" if has_grad else "FROZEN"
        print(f"  Layer {i:2d}: {tag}")

    trainable_params = llm_params + interface_params
    optimizer = AdamW(
        [
            {"params": llm_params, "lr": lm_lr, "weight_decay": 0.01},
            {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        fused=torch.cuda.is_available(),
    )

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    metrics_path = RESULTS_DIR / "phase2" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    p2_patience: PatienceTracker | None = None
    if patience_steps is not None:
        p2_patience = PatienceTracker(patience_steps, eval_every)

    # No synthetic templates in phase 2
    batch_gen.set_synth_probability(0.0)
    batch_gen.set_multi_op_fraction(0.0)
    batch_gen.set_asdiv_fraction(0.0)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    best_exact = 0.0
    final_step = total_steps

    for step in range(1, total_steps + 1):
        # Scheduled sampling
        if step <= warmup_steps:
            det_prob = 0.0
        else:
            ramp_progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            det_prob = min(ramp_progress * max_detector_prob, max_detector_prob)
        model.encoder.detector_prob = det_prob
        model.decoder_module.detector_prob = det_prob

        # Logit boost rampdown
        if step < boost_rampdown_start:
            cur_boost = boost_max
        elif step >= boost_rampdown_end:
            cur_boost = 0.0
        else:
            ramp = (step - boost_rampdown_start) / max(boost_rampdown_end - boost_rampdown_start, 1)
            cur_boost = boost_max * (1.0 - ramp)
        model.set_boost(cur_boost, digit_token_ids)

        batch = move_batch(batch_gen.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            enc_sup_loss = model.encoder.encoder_supervision_loss(batch)
            det_loss = model.encoder.detector_loss(batch)
            rp_loss = model.decoder_module.result_pred_loss(batch)
            dec_res_loss = model.decoder_residual_loss(digit_token_ids)
            loss = (
                main_loss
                + ARITHMETIC_FOCUS_WEIGHT * foc
                + ENCODER_SUP_WEIGHT * enc_sup_loss
                + DETECTOR_SUP_WEIGHT * det_loss
                + 1.0 * rp_loss
                + DECODER_SUP_WEIGHT * dec_res_loss
            )

        # Gradient routing: main_loss -> all trainable; interface losses -> interface only
        interface_only_loss = torch.tensor(0.0, device=device)
        if foc.requires_grad:
            interface_only_loss = interface_only_loss + ARITHMETIC_FOCUS_WEIGHT * foc
        if enc_sup_loss.requires_grad:
            interface_only_loss = interface_only_loss + ENCODER_SUP_WEIGHT * enc_sup_loss
        if det_loss.requires_grad:
            interface_only_loss = interface_only_loss + DETECTOR_SUP_WEIGHT * det_loss
        if rp_loss.requires_grad:
            interface_only_loss = interface_only_loss + 1.0 * rp_loss
        if dec_res_loss.requires_grad:
            interface_only_loss = interface_only_loss + DECODER_SUP_WEIGHT * dec_res_loss
        interface_only_loss = interface_only_loss / grad_accum

        retain_graph = bool(interface_only_loss.requires_grad)
        scaled_main = main_loss / grad_accum
        main_grads = torch.autograd.grad(
            scaled_main, trainable_params, retain_graph=retain_graph, allow_unused=True
        )
        for parameter, grad in zip(trainable_params, main_grads):
            if grad is None:
                continue
            if parameter.grad is None:
                parameter.grad = grad
            else:
                parameter.grad.add_(grad)
        if interface_only_loss.requires_grad:
            iface_grads = torch.autograd.grad(
                interface_only_loss, interface_params, allow_unused=True
            )
            for parameter, grad in zip(interface_params, iface_grads):
                if grad is None:
                    continue
                if parameter.grad is None:
                    parameter.grad = grad
                else:
                    parameter.grad.add_(grad)

        if step % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lm_loss": float(main_loss.detach().item()),
            "focus_loss": float(foc.detach().item()),
            "enc_sup": float(enc_sup_loss.detach().item()),
            "det_loss": float(det_loss.detach().item()),
            "rp_loss": float(rp_loss.detach().item()),
            "dec_res": float(dec_res_loss.detach().item()),
            "dec_scale": float(model.decoder_module.logit_scale.detach().item()),
            "det_prob": det_prob,
            "boost": cur_boost,
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(
                f"[step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} "
                f"foc={foc.item():.4f} enc_sup={enc_sup_loss.item():.4f} "
                f"det={det_loss.item():.4f} rp={rp_loss.item():.4f} "
                f"dec_res={dec_res_loss.item():.4f} "
                f"dec_scale={model.decoder_module.logit_scale.item():.3f} "
                f"boost={cur_boost:.1f} det_prob={det_prob:.3f}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_TRAIN_TEMPLATES, seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_NOVEL_TEMPLATES, seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [EVAL step {step}] "
                f"synth_train={train_probe['exact_match']:.3f} "
                f"synth_train_digit={train_probe['digit_accuracy']:.3f} "
                f"synth_novel={novel_probe['exact_match']:.3f} "
                f"synth_novel_digit={novel_probe['digit_accuracy']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            eval_record = {
                "step": step,
                "synth_train": train_probe["exact_match"],
                "synth_train_digit": train_probe["digit_accuracy"],
                "synth_novel": novel_probe["exact_match"],
                "synth_novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            }
            append_jsonl(RESULTS_DIR / "phase2" / "eval_probe.jsonl", eval_record)

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase2_best.pt")
                print(f"  New best: synth_train={best_exact:.3f}")

            if p2_patience is not None:
                p2_patience.update(step, exact_match=train_probe["exact_match"])
                if p2_patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    model.save_checkpoint(models_dir / f"phase2_step{step}.pt")
                    model.model.model.gradient_checkpointing_disable()
                    final_step = step
                    return final_step

            if train_probe["exact_match"] >= 1.0 and novel_probe["exact_match"] >= 1.0:
                print(f"Early stopping at step {step}: train_exact=1.0, novel_exact=1.0")
                model.save_checkpoint(models_dir / f"phase2_step{step}.pt")
                model.model.model.gradient_checkpointing_disable()
                final_step = step
                return final_step

            plot_training_summary(RESULTS_DIR)
            model.train()

    model.model.model.gradient_checkpointing_disable()
    return final_step


# -- Phase 3: Synthetic template training -------------------------------------------

def train_phase3(
    model: QwenArithmeticModel,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int],
    models_dir: Path,
) -> int:
    total_steps = cfg.get("total_steps", 8000)
    batch_size = cfg.get("batch_size", 16)
    lm_lr = cfg.get("lm_lr", 0.0)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 100)
    eval_every = cfg.get("eval_every", 200)
    eval_examples = cfg.get("eval_examples", 16)
    log_every = cfg.get("log_every", 100)
    weight_decay = cfg.get("weight_decay", 0.01)
    op_classifier_weight = cfg.get("op_classifier_weight", 1.0)
    confidence_threshold = cfg.get("confidence_threshold", 0.8)
    detector_anneal_steps = cfg.get("detector_anneal_steps", 0)
    patience_steps = cfg.get("patience_steps")

    curriculum = cfg.get("curriculum", {})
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

    model.to(device)
    model.base.model.model.gradient_checkpointing_enable()
    model.set_confidence_threshold(confidence_threshold)
    model.set_boost(0.0, digit_token_ids)

    # Build optimizer -- interface only (lm_lr=0 means frozen backbone)
    interface_params = model.interface_parameters()
    _, llm_params = model.base.trainable_parameter_groups()

    param_groups = [
        {"params": interface_params, "lr": interface_lr, "weight_decay": weight_decay},
    ]
    if lm_lr > 0:
        param_groups.append({"params": llm_params, "lr": lm_lr, "weight_decay": weight_decay})
    else:
        for p in llm_params:
            p.requires_grad_(False)

    optimizer = AdamW(param_groups, betas=(0.9, 0.999), fused=torch.cuda.is_available())
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup_steps, 1)))

    lm_head_weight = model.model.lm_head.weight
    target_wp_prob = batch_gen.synth_probability

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    metrics_path = RESULTS_DIR / "phase3" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Steps: {total_steps}, Batch size: {batch_size}")
    print(f"  Arith fraction: {batch_gen.arith_fraction}, WP fraction: {batch_gen.synth_fraction}")
    print(f"  Curriculum: WP ramp {synth_ramp_start}-{synth_ramp_end}, multi-op from {multi_op_from}")

    best_path = models_dir / "best.pt"
    final_path = models_dir / "final.pt"
    model.train()
    best_acc = 0.0

    for step in range(1, total_steps + 1):
        detector_prob = min(1.0, step / max(detector_anneal_steps, 1)) if detector_anneal_steps > 0 else 1.0
        model.encoder.detector_prob = detector_prob
        model.decoder_module.detector_prob = detector_prob

        # Curriculum: all 4 ops from the start
        batch_gen.set_ops_allowed(None)

        # Arithmetic operand count ramp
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

        # Multi-op WP
        if multi_op_from > 0 and step >= multi_op_from:
            ramp = min(1.0, (step - multi_op_from) / max(multi_op_ramp_steps, 1))
            batch_gen.set_multi_op_fraction(0.3 * ramp)
        else:
            batch_gen.set_multi_op_fraction(0.0)

        # ASDIV
        if asdiv_from > 0 and step >= asdiv_from and asdiv_records:
            if not batch_gen.asdiv_records:
                batch_gen.set_asdiv_records(asdiv_records)
            ramp = min(1.0, (step - asdiv_from) / max(asdiv_ramp_steps, 1))
            batch_gen.set_asdiv_fraction(0.3 * ramp)
        else:
            batch_gen.set_asdiv_fraction(0.0)

        batch = move_batch(batch_gen.next_batch(batch_size), device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)

            lm_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            enc_loss = model.encoder.encoder_supervision_loss(batch)
            dec_res_loss = model.base.decoder_residual_loss(digit_token_ids)
            det_loss = model.encoder.detector_loss(batch)
            rp_loss = model.decoder_module.result_pred_loss(batch)
            op_cls_loss = model.op_classifier_loss(batch)

            loss = (lm_loss + foc + ENCODER_SUP_WEIGHT * enc_loss
                    + DECODER_SUP_WEIGHT * dec_res_loss
                    + DETECTOR_SUP_WEIGHT * det_loss + 1.0 * rp_loss
                    + op_classifier_weight * op_cls_loss)

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % log_every == 0 or step == 1:
            print(
                f"[Step {step}/{total_steps}] loss={loss.item():.4f} "
                f"lm={lm_loss.item():.3f} foc={foc.item():.3f} "
                f"enc={enc_loss.item():.3f} dec_res={dec_res_loss.item():.3f} "
                f"det={det_loss.item():.3f} rp={rp_loss.item():.3f} "
                f"op_cls={op_cls_loss.item():.3f}",
                flush=True,
            )

        # Detailed probes
        probe_record: dict[str, float] = {}
        if step % 50 == 0:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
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
            "dec_res_loss": float(dec_res_loss.item()),
            "det_loss": float(det_loss.item()),
            "rp_loss": float(rp_loss.item()),
            "op_cls_loss": float(op_cls_loss.item()),
            **probe_record,
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % eval_every == 0 or step == total_steps:
            synth_train = evaluate_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_TRAIN_TEMPLATES, seed=5555,
            )
            synth_novel = evaluate_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_NOVEL_TEMPLATES, seed=5556,
            )
            arith = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_TRAIN_TEMPLATES, seed=9999,
            )

            # Multi-op evaluation
            multi_op_train_exact = 0.0
            multi_op_novel_exact = 0.0
            if multi_op_from > 0 and step >= multi_op_from:
                mop_train = evaluate_multi_op_synthetic(
                    model, tokenizer, device, eval_examples,
                    SYNTH_MULTI_TRAIN_TEMPLATES, seed=5557,
                )
                mop_novel = evaluate_multi_op_synthetic(
                    model, tokenizer, device, eval_examples,
                    SYNTH_MULTI_NOVEL_TEMPLATES, seed=5558,
                )
                multi_op_train_exact = mop_train["exact_match"]
                multi_op_novel_exact = mop_novel["exact_match"]

            print(
                f"  Step {step}: "
                f"synth_train={synth_train['exact_match']:.3f} "
                f"synth_novel={synth_novel['exact_match']:.3f} "
                f"arith={arith['exact_match']:.3f} "
                f"op_acc={synth_train['op_accuracy']:.3f}",
            )
            if multi_op_from > 0 and step >= multi_op_from:
                print(f"    multi_op: train={multi_op_train_exact:.3f} novel={multi_op_novel_exact:.3f}")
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
            }
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                if k in synth_train:
                    eval_record[f"synth_train_{name}"] = synth_train[k]
                if k in synth_novel:
                    eval_record[f"synth_novel_{name}"] = synth_novel[k]
            append_jsonl(RESULTS_DIR / "phase3" / "eval_probe.jsonl", eval_record)

            final_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(final_path)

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

    # Unfreeze backbone
    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(True)
    model.base.model.model.gradient_checkpointing_disable()
    return step


# -- Phase 4: ASDIV real word problem fine-tuning ------------------------------

def train_phase4(
    model: QwenArithmeticModel,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int],
    models_dir: Path,
) -> int:
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 16)
    lm_lr = cfg.get("lm_lr", 0.0)
    interface_lr = cfg.get("interface_lr", 1e-4)
    warmup_steps = cfg.get("warmup_steps", 100)
    eval_every = cfg.get("eval_every", 200)
    eval_examples = cfg.get("eval_examples", 16)
    log_every = cfg.get("log_every", 100)
    weight_decay = cfg.get("weight_decay", 0.01)
    op_classifier_weight = cfg.get("op_classifier_weight", 1.0)
    confidence_threshold = cfg.get("confidence_threshold", 0.8)
    patience_steps = cfg.get("patience_steps")
    max_operands = cfg.get("max_operands", 20)
    multi_op_fraction = cfg.get("multi_op_fraction", 0.3)

    curriculum = cfg.get("curriculum", {})
    asdiv_ramp_start = curriculum.get("asdiv_ramp_start", 0)
    asdiv_ramp_end = curriculum.get("asdiv_ramp_end", 1000)
    asdiv_max_fraction = curriculum.get("asdiv_max_fraction", 0.4)

    # Load ASDIV records
    asdiv_train_records = load_word_problem_records("train", datasets=["asdiv", "gsm8k"])
    asdiv_val_records = load_word_problem_records("validation", datasets=["asdiv", "gsm8k"])
    asdiv_test_records = load_word_problem_records("test", datasets=["asdiv", "gsm8k"])
    print(f"  ASDIV records: train={len(asdiv_train_records)}, val={len(asdiv_val_records)}, test={len(asdiv_test_records)}")

    model.to(device)
    model.base.model.model.gradient_checkpointing_enable()
    model.set_confidence_threshold(confidence_threshold)
    model.set_boost(0.0, digit_token_ids)

    # Set phase3 distribution as starting point
    batch_gen.set_max_operands(max_operands)
    batch_gen.set_multi_op_fraction(multi_op_fraction)
    batch_gen.set_ops_allowed(None)
    batch_gen.set_asdiv_records(asdiv_train_records)

    # Build optimizer -- interface only (lm_lr=0 means frozen backbone)
    interface_params = model.interface_parameters()
    _, llm_params = model.base.trainable_parameter_groups()

    param_groups = [
        {"params": interface_params, "lr": interface_lr, "weight_decay": weight_decay},
    ]
    if lm_lr > 0:
        param_groups.append({"params": llm_params, "lr": lm_lr, "weight_decay": weight_decay})
    else:
        for p in llm_params:
            p.requires_grad_(False)

    optimizer = AdamW(param_groups, betas=(0.9, 0.999), fused=torch.cuda.is_available())
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup_steps, 1)))

    lm_head_weight = model.model.lm_head.weight

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    metrics_path = RESULTS_DIR / "phase4" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Steps: {total_steps}, Batch size: {batch_size}")
    print(f"  Arith fraction: {batch_gen.arith_fraction}, WP fraction: {batch_gen.synth_probability}")
    print(f"  Multi-op fraction: {multi_op_fraction}")
    print(f"  ASDIV ramp: {asdiv_ramp_start}-{asdiv_ramp_end}, max fraction: {asdiv_max_fraction}")

    best_path = models_dir / "phase4_best.pt"
    final_path = models_dir / "phase4_final.pt"
    model.train()
    best_acc = 0.0

    for step in range(1, total_steps + 1):
        model.encoder.detector_prob = 1.0
        model.decoder_module.detector_prob = 1.0

        # ASDIV fraction ramp
        if step < asdiv_ramp_start:
            batch_gen.set_asdiv_fraction(0.0)
        elif step < asdiv_ramp_end:
            ramp = (step - asdiv_ramp_start) / max(asdiv_ramp_end - asdiv_ramp_start, 1)
            batch_gen.set_asdiv_fraction(asdiv_max_fraction * ramp)
        else:
            batch_gen.set_asdiv_fraction(asdiv_max_fraction)

        batch = move_batch(batch_gen.next_batch(batch_size), device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)

            lm_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            enc_loss = model.encoder.encoder_supervision_loss(batch)
            dec_res_loss = model.base.decoder_residual_loss(digit_token_ids)
            det_loss = model.encoder.detector_loss(batch)
            rp_loss = model.decoder_module.result_pred_loss(batch)
            op_cls_loss = model.op_classifier_loss(batch)

            loss = (lm_loss + foc + ENCODER_SUP_WEIGHT * enc_loss
                    + DECODER_SUP_WEIGHT * dec_res_loss
                    + DETECTOR_SUP_WEIGHT * det_loss + 1.0 * rp_loss
                    + op_classifier_weight * op_cls_loss)

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % log_every == 0 or step == 1:
            print(
                f"[Step {step}/{total_steps}] loss={loss.item():.4f} "
                f"lm={lm_loss.item():.3f} foc={foc.item():.3f} "
                f"enc={enc_loss.item():.3f} dec_res={dec_res_loss.item():.3f} "
                f"det={det_loss.item():.3f} rp={rp_loss.item():.3f} "
                f"op_cls={op_cls_loss.item():.3f} "
                f"asdiv_frac={batch_gen.asdiv_fraction:.2f}",
                flush=True,
            )

        # Detailed probes
        probe_record: dict[str, float] = {}
        if step % 50 == 0:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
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
            "dec_res_loss": float(dec_res_loss.item()),
            "det_loss": float(det_loss.item()),
            "rp_loss": float(rp_loss.item()),
            "op_cls_loss": float(op_cls_loss.item()),
            "asdiv_fraction": batch_gen.asdiv_fraction,
            **probe_record,
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % eval_every == 0 or step == total_steps:
            # Synthetic WP eval (maintain existing performance)
            synth_train = evaluate_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_TRAIN_TEMPLATES, seed=5555,
            )
            synth_novel = evaluate_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_NOVEL_TEMPLATES, seed=5556,
            )
            arith = evaluate_arithmetic(
                model, tokenizer, device, eval_examples,
                ARITH_TRAIN_TEMPLATES, seed=9999,
            )

            # Multi-op eval
            mop_train = evaluate_multi_op_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_MULTI_TRAIN_TEMPLATES, seed=5557,
            )
            mop_novel = evaluate_multi_op_synthetic(
                model, tokenizer, device, eval_examples,
                SYNTH_MULTI_NOVEL_TEMPLATES, seed=5558,
            )

            # ASDIV eval
            asdiv_val = evaluate_asdiv(
                model, tokenizer, device, eval_examples,
                asdiv_val_records, seed=6000 + step,
            )

            print(
                f"  Step {step}: "
                f"synth_train={synth_train['exact_match']:.3f} "
                f"synth_novel={synth_novel['exact_match']:.3f} "
                f"arith={arith['exact_match']:.3f} "
                f"asdiv={asdiv_val['exact_match']:.3f} ({asdiv_val['attempted']} attempted)",
            )
            print(
                f"    multi_op: train={mop_train['exact_match']:.3f} novel={mop_novel['exact_match']:.3f}"
            )
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                wp_t = synth_train.get(k, 0)
                wp_n = synth_novel.get(k, 0)
                asdiv_v = asdiv_val.get(k, 0)
                print(f"    {name}: synth_train={wp_t:.3f} synth_novel={wp_n:.3f} asdiv={asdiv_v:.3f}")

            eval_record = {
                "step": step,
                "synth_train": synth_train["exact_match"],
                "synth_train_digit": synth_train["digit_accuracy"],
                "synth_novel": synth_novel["exact_match"],
                "synth_novel_digit": synth_novel["digit_accuracy"],
                "arith_exact": arith["exact_match"],
                "arith_digit": arith["digit_accuracy"],
                "op_accuracy": synth_train["op_accuracy"],
                "multi_op_train": mop_train["exact_match"],
                "multi_op_novel": mop_novel["exact_match"],
                "wp_novel": asdiv_val["exact_match"],
                "wp_novel_digit": asdiv_val["digit_accuracy"],
                "wp_novel_op_acc": asdiv_val["op_accuracy"],
                "wp_novel_attempted": asdiv_val["attempted"],
            }
            for name in ['add', 'sub', 'mul', 'div']:
                k = f"{name}_exact"
                if k in synth_train:
                    eval_record[f"synth_train_{name}"] = synth_train[k]
                if k in synth_novel:
                    eval_record[f"synth_novel_{name}"] = synth_novel[k]
                if k in asdiv_val:
                    eval_record[f"wp_novel_{name}"] = asdiv_val[k]
            append_jsonl(RESULTS_DIR / "phase4" / "eval_probe.jsonl", eval_record)

            final_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(final_path)

            if patience is not None:
                # Track ASDIV val accuracy as the patience metric
                patience.update(
                    step,
                    exact_match=asdiv_val["exact_match"],
                    digit_accuracy=asdiv_val["digit_accuracy"],
                )
                if patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    break

            # Use combined metric for best checkpoint
            combined = 0.5 * synth_novel["exact_match"] + 0.5 * asdiv_val["exact_match"]
            if combined > best_acc:
                best_acc = combined
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(best_path)
                print(f"  New best: combined={best_acc:.3f} (synth_novel={synth_novel['exact_match']:.3f}, asdiv={asdiv_val['exact_match']:.3f})")

            plot_training_summary(RESULTS_DIR)
            model.train()

    # Save final
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(final_path)

    # Unfreeze backbone
    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(True)
    model.base.model.model.gradient_checkpointing_disable()
    return step


# -- Main ---------------------------------------------------------------------

def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser(description="Train Qwen + two-layer arithmetic program.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_qwen_arithmetic.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-phase1", action="store_true", help="Skip phase 1 and load checkpoint")
    parser.add_argument("--skip-phase2", action="store_true", help="Skip phase 2 and load checkpoint")
    parser.add_argument("--skip-phase3", action="store_true", help="Skip phase 3 and load checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config, {
        "seed": args.seed,
    })

    seed = cfg.get("seed", 2026)
    encoder_layer = cfg.get("encoder_layer", 5)
    decoder_layer = cfg.get("decoder_layer", 25)
    classifier_layer = cfg.get("classifier_layer", 14)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    p4 = cfg.get("phase4", {})
    eval_cfg = cfg.get("eval", {})
    paths = cfg.get("paths", {})
    models_dir = Path(paths.get("models_dir", MODELS_ROOT / "qwen_arithmetic"))
    final_eval_examples = eval_cfg.get("final_num_examples", 256)
    inline_eval_examples = eval_cfg.get("num_examples", 16)

    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    RESULTS_DIR = timestamped_results_dir("qwen_arithmetic")
    setup_log_tee(RESULTS_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_qwen_tokenizer()
    digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]

    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50_000, tokenizer_name="qwen3")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name="qwen3")

    print(f"Encoder layer: {encoder_layer}, Decoder layer: {decoder_layer}, Classifier layer: {classifier_layer}")

    # -- Phase 1: Base LLM arithmetic pre-training (no solver) ----------------
    phase1_best = models_dir / "phase1_best.pt"
    phase1_from_p1 = phase1_best.exists()

    if args.skip_phase1 and phase1_from_p1:
        print(f"Skipping Phase 1, checkpoint exists: {phase1_best}")
    elif p1:
        print("\n" + "=" * 70)
        print("PHASE 1: Base LLM arithmetic pre-training (no solver)")
        print(f"  Training layers {encoder_layer}, {decoder_layer}, lm_head, model.norm")
        print("=" * 70)

        plain_model = PlainQwenWrapper()
        plain_model.freeze_for_phase1(encoder_layer, decoder_layer)

        arith_frac = p1.get("arith_fraction", 0.5)
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer, lang_train, arith_frac, 0.0, seed + 500,
        )
        train_phase1(
            plain_model, batch_gen, device, tokenizer, lang_val,
            cfg=p1, seed=seed, models_dir=models_dir,
        )

        plain_model.save_checkpoint(models_dir / "phase1_final.pt")
        print(f"Phase 1 complete. Saved to {models_dir / 'phase1_final.pt'}")

        # Free phase-1 model before building the solver model
        del plain_model
        torch.cuda.empty_cache()
        phase1_from_p1 = True

    # -- Phase 2: Base arithmetic training ------------------------------------
    phase2_ckpt = models_dir / "phase2_best.pt"
    phase2_final = models_dir / "phase2_final.pt"

    if args.skip_phase2 and (phase2_ckpt.exists() or phase2_final.exists()):
        ckpt = phase2_ckpt if phase2_ckpt.exists() else phase2_final
        print(f"Skipping Phase 2, loading checkpoint: {ckpt}")
        base_model = QwenArithmeticLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        base_model.load_checkpoint(ckpt)
    else:
        print("\n" + "=" * 70)
        print("PHASE 2: Base arithmetic training (Qwen + ArithmeticProgram)")
        print(f"  Encoder at layer {encoder_layer}, Decoder at layer {decoder_layer}")
        print(f"  Frozen: layers 0-{encoder_layer-1} + {encoder_layer+1}-{decoder_layer-1} + embed_tokens")
        print(f"  Trained: layers {encoder_layer}, {decoder_layer}, lm_head, model.norm")
        print("=" * 70)

        if phase1_from_p1:
            base_model = PlainQwenWrapper.load_into_arithmetic_lm(
                phase1_best, encoder_layer, decoder_layer,
            )
        else:
            base_model = QwenArithmeticLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)

        arith_frac = p2.get("arith_fraction", 0.5)
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer, lang_train, arith_frac, 0.0, seed + 1000,
        )
        train_phase2(
            base_model, batch_gen, device, tokenizer, lang_val,
            cfg=p2, seed=seed, digit_token_ids=digit_token_ids, models_dir=models_dir,
        )

        base_model.save_checkpoint(phase2_final)
        print(f"Phase 2 complete. Saved to {phase2_final}")

    # -- Phase 3: Synthetic template training ---------------------------------------
    phase3_best = models_dir / "best.pt"
    phase3_final = models_dir / "final.pt"

    if args.skip_phase3 and (phase3_best.exists() or phase3_final.exists()):
        ckpt = phase3_best if phase3_best.exists() else phase3_final
        print(f"Skipping Phase 3, loading checkpoint: {ckpt}")
        model = QwenArithmeticModel(base_model, classifier_layer=classifier_layer)
        model.set_digit_token_ids(digit_token_ids)
        model.load_checkpoint(ckpt)
    else:
        print("\n" + "=" * 70)
        print("PHASE 3: Synthetic template training (QwenArithmeticModel)")
        print(f"  Classifier at layer {classifier_layer}")
        print("=" * 70)

        model = QwenArithmeticModel(base_model, classifier_layer=classifier_layer)
        model.set_digit_token_ids(digit_token_ids)

        arith_frac = p3.get("arith_fraction", 0.20)
        synth_frac = p3.get("synth_fraction", 0.30)
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer, lang_train, arith_frac, synth_frac, seed + 2000,
        )

        train_phase3(
            model, batch_gen, device, tokenizer, lang_val,
            cfg=p3, seed=seed, digit_token_ids=digit_token_ids, models_dir=models_dir,
        )

    # -- Phase 4: ASDIV real word problem fine-tuning -------------------------
    if p4:
        print("\n" + "=" * 70)
        print("PHASE 4: ASDIV real word problem fine-tuning")
        print("=" * 70)

        arith_frac = p4.get("arith_fraction", 0.20)
        synth_frac = p4.get("synth_fraction", 0.30)
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer, lang_train, arith_frac, synth_frac, seed + 3000,
        )

        final_step = train_phase4(
            model, batch_gen, device, tokenizer, lang_val,
            cfg=p4, seed=seed, digit_token_ids=digit_token_ids, models_dir=models_dir,
        )
    else:
        final_step = 0

    # -- Final evaluation -----------------------------------------------------
    print("\n" + "=" * 70)
    print(f"FINAL EVALUATION ({final_eval_examples} examples per template set)")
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
        "final_step": final_step,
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
