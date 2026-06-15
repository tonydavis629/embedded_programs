"""Train Qwen3-0.6B + two-layer arithmetic_sci program (encoder + decoder).

Architecture:
  QwenArithmeticSciLM splices a QwenArithmeticSciEncoder into an early Qwen layer
  (layer 5) and a QwenArithmeticSciDecoder into a late layer (layer 25).  The encoder
  reads mantissa+exponent operand digits and runs the compiled NumericalProgram; the
  decoder uses cross-attention to inject digit information into logit space after RMSNorm.

4-phase curriculum:
  Phase 1: Base LLM arithmetic pre-training (no solver connected).
  Phase 2: Base arithmetic training with scheduled sampling.
  Phase 3: Synthetic template training with OperationClassifier.
  Phase 4: ASDIV real word problem fine-tuning.

Config: scripts/train/configs/train_qwen_arithmetic_sci.yaml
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

from embedded_programs.compiled_models.arithmetic.arithmetic_sci import (
    SCI_MAX_OPERANDS,
    SCI_MAX_OPS,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT,
    expression_detector_loss_detailed,
    result_predictor_loss_detailed,
)
from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    ARITHMETIC_FOCUS_WEIGHT,
    DECODER_SUP_WEIGHT,
    DETECTOR_SUP_WEIGHT,
    DTYPE,
    ENCODER_SUP_WEIGHT,
    MODELS_ROOT,
    QWEN_DIM,
    QWEN_MODEL_NAME,
    SEQ_LEN,
)
from embedded_programs.data.arithmetic import (
    OP_ADD,
    OP_DIV,
    OP_MUL,
    OP_NOP,
    OP_SUB,
)
from embedded_programs.data.arithmetic_sci import (
    ARITH_SCI_NOVEL_TEMPLATES,
    ARITH_SCI_TRAIN_TEMPLATES,
    SCI_INPUT_POS_SIZE,
    SCI_OUT_WIDTH,
    ArithmeticSciEncoder,
    collate_examples,
)
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.models.arithmetic.qwen_arithmetic_sci_base_model import (
    QwenArithmeticSciLM,
)
from embedded_programs.models.arithmetic.qwen_arithmetic_sci_model import (
    QwenArithmeticSciModel,
)
from embedded_programs.runtime import (
    load_qwen_tokenizer,
    set_global_seed,
    setup_environment,
)
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import (
    PatienceTracker,
    append_jsonl,
    arithmetic_focus_loss,
)
from embedded_programs.visualization import plot_training_summary

EVAL_BATCH_SIZE = 32
RESULTS_DIR: Path
PLOT_EVERY: int = 100

OP_NAMES = {OP_ADD: 'ADD', OP_SUB: 'SUB', OP_MUL: 'MUL', OP_DIV: 'DIV'}


class PlainQwenWrapper(nn.Module):
    """Thin wrapper around Qwen for phase 1 (no solver)."""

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
        self.model.model.embed_tokens.requires_grad_(False)
        for i, layer in enumerate(self.model.model.layers):
            if i not in (encoder_layer, decoder_layer):
                layer.requires_grad_(False)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"qwen_state_dict": self.model.state_dict()}, path)

    @staticmethod
    def load_into_arithmetic_sci_lm(
        ckpt_path: Path, encoder_layer: int, decoder_layer: int,
    ) -> QwenArithmeticSciLM:
        model = QwenArithmeticSciLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.model.load_state_dict(ckpt["qwen_state_dict"], strict=False)
        print(f"Loaded phase-1 base weights from {ckpt_path} into QwenArithmeticSciLM")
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
        "is_arithmetic_sci": torch.zeros(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, SCI_INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, SCI_INPUT_POS_SIZE), dtype=torch.long),
        "input_exponents": torch.zeros((bs, SCI_MAX_OPERANDS), dtype=torch.long),
        "prediction_positions": torch.full((bs, SCI_OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, SCI_MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, SCI_MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, SCI_MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, SCI_OUT_WIDTH), dtype=torch.long),
    }


class ArithmeticSciMixedBatchGenerator:
    """Generates batches mixing arithmetic_sci samples with language samples."""

    def __init__(
        self,
        tokenizer,
        language_chunks: torch.Tensor,
        arith_fraction: float,
        seed: int,
    ):
        self.tokenizer = tokenizer
        self.language_chunks = language_chunks
        self.lang_idx = 0
        self.rng = random.Random(seed)
        self.encoder = ArithmeticSciEncoder(tokenizer)
        self.arith_fraction = arith_fraction
        self.ops_allowed: list[str] | None = None
        self.max_operands: int | None = None

    def set_ops_allowed(self, ops: list[str] | None) -> None:
        self.ops_allowed = ops

    def set_max_operands(self, n: int) -> None:
        self.max_operands = n

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.arith_fraction:
                num_op = None
                if self.max_operands is not None:
                    num_op = self.rng.randint(2, min(self.max_operands, SCI_MAX_OPERANDS))
                examples.append(self.encoder.build_sample(
                    self.rng,
                    num_operands=num_op,
                    templates=ARITH_SCI_TRAIN_TEMPLATES,
                    training=True,
                    ops_allowed=self.ops_allowed,
                ))
            else:
                chunk = self.language_chunks[self.lang_idx % len(self.language_chunks)]
                self.lang_idx += 1
                examples.append(self.encoder.build_language_example(chunk))
        return collate_examples(examples)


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
def evaluate_arithmetic_sci(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    num_examples: int,
    templates: tuple,
    seed: int,
) -> dict[str, Any]:
    """Evaluate on sci arithmetic expressions via autoregressive generation."""
    model.eval()
    encoder = ArithmeticSciEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    mantissa_correct = 0
    exponent_correct = 0
    digit_correct = 0
    digit_total = 0
    total = 0

    per_op: dict[str, dict[str, int]] = {}
    for op in ['+', '-', '*', '/']:
        per_op[op] = {"exact": 0, "total": 0}

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        try:
            sample = encoder.build_sample(rng, templates=templates, training=False)
        except Exception:
            continue
        pending.append(sample)
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_sci_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            mantissa_correct += r["mantissa_correct"]
            exponent_correct += r["exponent_correct"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            total += r["total"]
            pending = []
    if pending:
        r = _eval_sci_batch(model, tokenizer, device, pending)
        exact += r["exact"]
        mantissa_correct += r["mantissa_correct"]
        exponent_correct += r["exponent_correct"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]
        total += r["total"]

    n = max(total, 1)
    return {
        "exact_match": exact / n,
        "mantissa_accuracy": mantissa_correct / n,
        "exponent_accuracy": exponent_correct / n,
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _eval_sci_batch(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
    exact = 0
    mantissa_correct = 0
    exponent_correct = 0
    digit_correct = 0
    digit_total = 0

    num_result_digits = max(e["num_result_tokens"] for e in pending)
    tokens_per_digit = len(tokenizer.encode(" 0", add_special_tokens=False))
    num_gen_tokens = num_result_digits * tokens_per_digit

    sequences = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_gen_tokens):
        batch = _build_gen_batch(tokenizer, pending, sequences)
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
        is_exact = int(cd == len(expected_digits))
        exact += is_exact
        digit_correct += cd
        digit_total += len(expected_digits)

        # Check mantissa and exponent separately
        # output_digits layout: [mantissa..., sign, exponent...]
        out_m = ex["output_mantissa"]
        out_e = ex["output_exponent"]
        m_str = str(abs(out_m)) if out_m != 0 else "0"
        e_str = str(abs(out_e)) if out_e != 0 else "0"

        m_len = len(m_str)
        if len(pred_digits) >= m_len:
            pred_m_digits = pred_digits[:m_len]
            expected_m_digits = [int(c) for c in m_str]
            if pred_m_digits == expected_m_digits:
                mantissa_correct += 1
        if len(pred_digits) > m_len:
            # After mantissa digits + sign, check exponent digits
            e_start = m_len + 1  # skip sign
            if len(pred_digits) >= e_start + len(e_str):
                pred_e_digits = pred_digits[e_start:e_start + len(e_str)]
                expected_e_digits = [int(c) for c in e_str]
                if pred_e_digits == expected_e_digits:
                    exponent_correct += 1

    return {
        "exact": exact,
        "mantissa_correct": mantissa_correct,
        "exponent_correct": exponent_correct,
        "digit_correct": digit_correct,
        "digit_total": digit_total,
        "total": len(pending),
    }


def _build_gen_batch(
    tokenizer,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch for sci arithmetic."""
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
        "is_arithmetic_sci": torch.ones(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, SCI_INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, SCI_INPUT_POS_SIZE), dtype=torch.long),
        "input_exponents": torch.zeros((bs, SCI_MAX_OPERANDS), dtype=torch.long),
        "prediction_positions": torch.full((bs, SCI_OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, SCI_MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, SCI_MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, SCI_MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, SCI_OUT_WIDTH), dtype=torch.long),
    }


# -- Phase 1: Base LLM arithmetic pre-training (no solver) -------------------

def train_phase1(
    model: PlainQwenWrapper,
    batch_gen: ArithmeticSciMixedBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    models_dir: Path,
) -> None:
    total_steps = cfg.get("total_steps", 3000)
    batch_size = cfg.get("batch_size", 48)
    lr = cfg.get("lr", 3e-5)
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
            train_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_TRAIN_TEMPLATES, seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_NOVEL_TEMPLATES, seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [P1 EVAL step {step}] "
                f"train_exact={train_probe['exact_match']:.3f} "
                f"train_digit={train_probe['digit_accuracy']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "train_digit": train_probe["digit_accuracy"],
                "novel_exact": novel_probe["exact_match"],
                "ppl": ppl,
            }
            append_jsonl(RESULTS_DIR / "phase1" / "eval_probe.jsonl", eval_record)

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase1_best.pt")
                print(f"  New best: train_exact={best_exact:.3f}")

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
    model: QwenArithmeticSciLM,
    batch_gen: ArithmeticSciMixedBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int],
    models_dir: Path,
) -> int:
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 24)
    lm_lr = cfg.get("lm_lr", 3e-6)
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

        # Gradient routing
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
            train_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_TRAIN_TEMPLATES, seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_NOVEL_TEMPLATES, seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [EVAL step {step}] "
                f"train_exact={train_probe['exact_match']:.3f} "
                f"train_digit={train_probe['digit_accuracy']:.3f} "
                f"train_m_acc={train_probe['mantissa_accuracy']:.3f} "
                f"train_e_acc={train_probe['exponent_accuracy']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "train_digit": train_probe["digit_accuracy"],
                "train_mantissa": train_probe["mantissa_accuracy"],
                "train_exponent": train_probe["exponent_accuracy"],
                "novel_exact": novel_probe["exact_match"],
                "novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            }
            append_jsonl(RESULTS_DIR / "phase2" / "eval_probe.jsonl", eval_record)

            if train_probe["exact_match"] > best_exact:
                best_exact = train_probe["exact_match"]
                model.save_checkpoint(models_dir / "phase2_best.pt")
                print(f"  New best: train_exact={best_exact:.3f}")

            if p2_patience is not None:
                p2_patience.update(step, exact_match=train_probe["exact_match"])
                if p2_patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    model.save_checkpoint(models_dir / f"phase2_step{step}.pt")
                    model.model.model.gradient_checkpointing_disable()
                    final_step = step
                    return final_step

            if train_probe["exact_match"] >= 1.0 and novel_probe["exact_match"] >= 1.0:
                print(f"Early stopping at step {step}: perfect accuracy")
                model.save_checkpoint(models_dir / f"phase2_step{step}.pt")
                model.model.model.gradient_checkpointing_disable()
                final_step = step
                return final_step

            plot_training_summary(RESULTS_DIR)
            model.train()

    model.model.model.gradient_checkpointing_disable()
    return final_step


# -- Phase 3: Word problem training -------------------------------------------

def train_phase3(
    model: QwenArithmeticSciModel,
    batch_gen: ArithmeticSciMixedBatchGenerator,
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

    model.to(device)
    model.base.model.model.gradient_checkpointing_enable()
    model.set_confidence_threshold(confidence_threshold)
    model.set_boost(0.0, digit_token_ids)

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

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    metrics_path = RESULTS_DIR / "phase3" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    best_path = models_dir / "best.pt"
    final_path = models_dir / "final.pt"
    model.train()
    best_acc = 0.0

    for step in range(1, total_steps + 1):
        detector_prob = min(1.0, step / max(detector_anneal_steps, 1)) if detector_anneal_steps > 0 else 1.0
        model.encoder.detector_prob = detector_prob
        model.decoder_module.detector_prob = detector_prob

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
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_TRAIN_TEMPLATES, seed=5555,
            )
            novel_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_NOVEL_TEMPLATES, seed=5556,
            )

            print(
                f"  Step {step}: "
                f"train_exact={train_probe['exact_match']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f} "
                f"train_m={train_probe['mantissa_accuracy']:.3f} "
                f"train_e={train_probe['exponent_accuracy']:.3f}",
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "train_digit": train_probe["digit_accuracy"],
                "novel_exact": novel_probe["exact_match"],
                "novel_digit": novel_probe["digit_accuracy"],
            }
            append_jsonl(RESULTS_DIR / "phase3" / "eval_probe.jsonl", eval_record)

            final_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(final_path)

            if patience is not None:
                patience.update(step, exact_match=novel_probe["exact_match"])
                if patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    break

            combined = novel_probe["exact_match"]
            if combined > best_acc:
                best_acc = combined
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(best_path)
                print(f"  New best: novel_exact={best_acc:.3f}")

            plot_training_summary(RESULTS_DIR)
            model.train()

    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(final_path)

    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(True)
    model.base.model.model.gradient_checkpointing_disable()
    return step


# -- Phase 4: ASDIV fine-tuning -----------------------------------------------

def train_phase4(
    model: QwenArithmeticSciModel,
    batch_gen: ArithmeticSciMixedBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int],
    models_dir: Path,
) -> int:
    total_steps = cfg.get("total_steps", 11000)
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

    model.to(device)
    model.base.model.model.gradient_checkpointing_enable()
    model.set_confidence_threshold(confidence_threshold)
    model.set_boost(0.0, digit_token_ids)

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

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    metrics_path = RESULTS_DIR / "phase4" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    best_path = models_dir / "phase4_best.pt"
    final_path = models_dir / "phase4_final.pt"
    model.train()
    best_acc = 0.0

    for step in range(1, total_steps + 1):
        model.encoder.detector_prob = 1.0
        model.decoder_module.detector_prob = 1.0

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
                f"lm={lm_loss.item():.3f} enc={enc_loss.item():.3f} "
                f"dec_res={dec_res_loss.item():.3f} op_cls={op_cls_loss.item():.3f}",
                flush=True,
            )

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
        }
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_TRAIN_TEMPLATES, seed=5555,
            )
            novel_probe = evaluate_arithmetic_sci(
                model, tokenizer, device, eval_examples,
                ARITH_SCI_NOVEL_TEMPLATES, seed=5556,
            )

            print(
                f"  Step {step}: "
                f"train_exact={train_probe['exact_match']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f}",
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "novel_exact": novel_probe["exact_match"],
            }
            append_jsonl(RESULTS_DIR / "phase4" / "eval_probe.jsonl", eval_record)

            final_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(final_path)

            if patience is not None:
                patience.update(step, exact_match=novel_probe["exact_match"])
                if patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    break

            combined = novel_probe["exact_match"]
            if combined > best_acc:
                best_acc = combined
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(best_path)
                print(f"  New best: novel_exact={best_acc:.3f}")

            plot_training_summary(RESULTS_DIR)
            model.train()

    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(final_path)

    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(True)
    model.base.model.model.gradient_checkpointing_disable()
    return step


# -- Main ----------------------------------------------------------------------

def main():
    global RESULTS_DIR, PLOT_EVERY

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_qwen_arithmetic_sci.yaml")
    parser.add_argument("--phase", type=int, default=None, help="Run only this phase (1-4)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 2026)
    encoder_layer = cfg.get("encoder_layer", 5)
    decoder_layer = cfg.get("decoder_layer", 25)
    classifier_layer = cfg.get("classifier_layer", 14)
    PLOT_EVERY = cfg.get("plot_every", 100)

    RESULTS_DIR = timestamped_results_dir("qwen_arithmetic_sci")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_log_tee(RESULTS_DIR)

    models_dir = Path(cfg.get("paths", {}).get(
        "models_dir", "/home/data/models/embedded_programs/qwen_arithmetic_sci"
    ))
    models_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(seed)
    setup_environment()

    tokenizer = load_qwen_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build digit token IDs
    digit_token_ids = []
    for d in range(10):
        tids = tokenizer.encode(f" {d}", add_special_tokens=False)
        digit_token_ids.append(tids[-1])

    # Load language chunks
    language_chunks = load_or_prepare_language_chunks(tokenizer, split="train")
    val_chunks = load_or_prepare_language_chunks(tokenizer, split="validation")

    # Save config
    with open(RESULTS_DIR / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    run_phase = args.phase

    # ── Phase 1 ──
    if run_phase is None or run_phase == 1:
        print("\n=== Phase 1: Base LLM pre-training ===")
        p1_model = PlainQwenWrapper()
        p1_model.freeze_for_phase1(encoder_layer, decoder_layer)

        arith_fraction = cfg.get("phase1", {}).get("arith_fraction", 0.50)
        p1_gen = ArithmeticSciMixedBatchGenerator(
            tokenizer, language_chunks, arith_fraction, seed
        )

        train_phase1(
            p1_model, p1_gen, device, tokenizer, val_chunks,
            cfg.get("phase1", {}), seed, models_dir,
        )
        p1_model.save_checkpoint(models_dir / "phase1_final.pt")
        del p1_model
        torch.cuda.empty_cache()

    # ── Phase 2 ──
    if run_phase is None or run_phase == 2:
        print("\n=== Phase 2: Solver training ===")
        p1_ckpt = models_dir / "phase1_best.pt"
        if not p1_ckpt.exists():
            p1_ckpt = models_dir / "phase1_final.pt"
        p2_model = PlainQwenWrapper.load_into_arithmetic_sci_lm(
            p1_ckpt, encoder_layer, decoder_layer,
        )
        p2_model.set_digit_token_ids(digit_token_ids)

        arith_fraction = cfg.get("phase2", {}).get("arith_fraction", 0.50)
        p2_gen = ArithmeticSciMixedBatchGenerator(
            tokenizer, language_chunks, arith_fraction, seed + 1
        )

        final_step = train_phase2(
            p2_model, p2_gen, device, tokenizer, val_chunks,
            cfg.get("phase2", {}), seed, digit_token_ids, models_dir,
        )
        p2_model.save_checkpoint(models_dir / "phase2_final.pt")
        del p2_model
        torch.cuda.empty_cache()

    # ── Phase 3 ──
    if run_phase is None or run_phase == 3:
        print("\n=== Phase 3: Word problem training ===")
        p2_ckpt = models_dir / "phase2_best.pt"
        if not p2_ckpt.exists():
            p2_ckpt = models_dir / "phase2_final.pt"
        p3_base = QwenArithmeticSciLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        p3_base.load_checkpoint(p2_ckpt)
        p3_model = QwenArithmeticSciModel(p3_base, classifier_layer=classifier_layer)
        p3_model.set_digit_token_ids(digit_token_ids)

        arith_fraction = cfg.get("phase3", {}).get("arith_fraction", 0.20)
        p3_gen = ArithmeticSciMixedBatchGenerator(
            tokenizer, language_chunks, arith_fraction, seed + 2
        )

        final_step = train_phase3(
            p3_model, p3_gen, device, tokenizer, val_chunks,
            cfg.get("phase3", {}), seed, digit_token_ids, models_dir,
        )
        del p3_model
        torch.cuda.empty_cache()

    # ── Phase 4 ──
    if run_phase is None or run_phase == 4:
        print("\n=== Phase 4: ASDIV fine-tuning ===")
        p3_ckpt = models_dir / "best.pt"
        if not p3_ckpt.exists():
            p3_ckpt = models_dir / "final.pt"
        p4_base = QwenArithmeticSciLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        p4_base.load_checkpoint(p3_ckpt)
        p4_model = QwenArithmeticSciModel(p4_base, classifier_layer=classifier_layer)
        p4_model.set_digit_token_ids(digit_token_ids)

        arith_fraction = cfg.get("phase4", {}).get("arith_fraction", 0.20)
        p4_gen = ArithmeticSciMixedBatchGenerator(
            tokenizer, language_chunks, arith_fraction, seed + 3
        )

        final_step = train_phase4(
            p4_model, p4_gen, device, tokenizer, val_chunks,
            cfg.get("phase4", {}), seed, digit_token_ids, models_dir,
        )
        del p4_model
        torch.cuda.empty_cache()

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
