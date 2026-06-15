"""
5-phase training script for the HornClause hybrid model on Llama 3.2-1B.

Phase 1: Baseline Llama on WikiText mixed with real ProofWriter NLI examples.
Phase 2: Hybrid Llama + HornClauseEngine on 100% synthetic data (depth-0).
Phase 3: Depth ramp — 100% synthetic, staged depth 0→3.
Phase 4: Real data ramp-in — synthetic fraction decreases from 70% to 30%.
Phase 5: Self-supervised on 100% real ProofWriter (text answer loss).

All hyperparameters are config-driven via YAML with CLI overrides.
Uses gradient accumulation (grad_accum) for larger effective batch size.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import PreTrainedTokenizerBase

from embedded_programs.config_loader import load_config
from embedded_programs.constants import LLAMA_MODEL_NAME
from embedded_programs.runtime import setup_environment, load_llama_tokenizer, set_global_seed
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.data.proofwriter import (
    PROOFWRITER_ROOT,
    PWProblem,
    iter_proofwriter_records,
    load_proofwriter_records,
    parse_proofwriter_record,
)
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine, PREDICATES, PRED_INDEX, N_PRED, N_UNARY, _is_universal_unary,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import MAX_ENTITY_SLOTS, MAX_PRED_SLOTS, MAX_RULES
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABEL_TO_INDEX as HC_LABEL_TO_INDEX
from embedded_programs.models.reasoning.horn_clause_model_llama import (
    BaselineLlamaNLI,
    HornClauseHybridLlama,
)
from embedded_programs.data.nli import build_nli_language_example, move_nli_batch
from embedded_programs.data.proofwriter_curriculum import (
    CurriculumPWBatchGenerator,
    build_language_only_batch,
    build_eval_batch,
    collate_pw_examples,
    encode_pw_natural_language,
    find_positions_in_ids,
    pw_focus_loss,
    build_oracle_targets,
    JsonlRandomAccess,
    LABELS,
    LABEL_TO_INDEX,
)
from embedded_programs.data.synthetic_horn_clause import SyntheticHornClauseSource
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

SEQ_LEN = 256
DTYPE = torch.bfloat16
EVAL_BATCH_SIZE = 48
PLOT_EVERY: int = 100

DEFAULT_RESULTS_DIR = Path("/home/apluser/embedded_programs/results/llama_horn_clause")
DEFAULT_MODELS_DIR = Path("/home/data/models/embedded_programs/llama_horn_clause")


def maybe_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_beta(phase: int, step: int, total_steps: int) -> float:
    if phase == 2:
        return 1.0 + (15.0 - 1.0) * min(step / max(total_steps, 1), 1.0)
    elif phase == 3:
        return 15.0 + (25.0 - 15.0) * min(step / max(total_steps, 1), 1.0)
    elif phase >= 4:
        return 25.0 + (30.0 - 25.0) * min(step / max(total_steps, 1), 1.0)
    return 1.0


def hybrid_param_groups(model: HornClauseHybridLlama):
    return model.trainable_parameter_groups()


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start:start + EVAL_BATCH_SIZE]
        batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
        batch = move_nli_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_proofwriter(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    split: str,
    max_records: int | None = None,
    desc: str | None = None,
) -> dict[str, Any]:
    maybe_empty_cache()
    model.to(device)
    model.eval()
    rng = random.Random(42)
    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    label_token_tensor = torch.tensor(
        [label_token_ids[label] for label in LABELS], dtype=torch.long, device=device,
    )
    correct = 0
    total = 0
    solver_correct = 0
    extraction_correct = 0
    extraction_total = 0
    engine = HornClauseEngine()
    by_label = {label: {"correct": 0, "total": 0} for label in LABELS}
    by_depth: dict[int, dict[str, int]] = {}
    pending_samples: list[dict[str, Any]] = []
    pending_problems: list[PWProblem] = []
    pending_records: list[dict[str, Any]] = []

    ep_layer = getattr(model, "ep_layer", None)

    def flush() -> None:
        nonlocal correct, total, solver_correct, extraction_correct, extraction_total
        if not pending_samples:
            return
        batch = build_eval_batch(tokenizer, pending_samples, pending_problems)
        batch = move_nli_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        pred_positions = batch["prediction_positions"][:, 0]
        rows = torch.arange(pred_positions.shape[0], device=device)
        answer_logits = outputs.logits[rows, pred_positions][:, label_token_tensor]
        pred_indices = answer_logits.argmax(dim=-1).tolist()

        extracted_answers = ep_layer.last_answers if ep_layer is not None else {}

        for idx, pred_idx in enumerate(pred_indices):
            record = pending_records[idx]
            true_label = {"True": "Yes", "False": "No"}.get(record["answer"], record["answer"])
            pred_label = LABELS[pred_idx]
            if pred_label == true_label:
                correct += 1
                by_label[true_label]["correct"] += 1
            by_label[true_label]["total"] += 1
            depth_val = record.get("depth")
            depth = int(depth_val) if depth_val is not None else -1
            if depth not in by_depth:
                by_depth[depth] = {"correct": 0, "total": 0}
            by_depth[depth]["total"] += 1
            if pred_label == true_label:
                by_depth[depth]["correct"] += 1
            raw_oracle = engine.solve(pending_problems[idx])
            oracle_label = {"True": "Yes", "False": "No"}.get(raw_oracle, raw_oracle)
            if oracle_label == true_label:
                solver_correct += 1
            if idx in extracted_answers:
                extracted_answer_idx = extracted_answers[idx][0]
                extraction_total += 1
                if LABELS[extracted_answer_idx] == oracle_label:
                    extraction_correct += 1
        total += len(pending_records)
        pending_samples.clear()
        pending_problems.clear()
        pending_records.clear()

    iterator = iter_proofwriter_records(split)
    for record in iterator:
        if max_records is not None and total + len(pending_records) >= max_records:
            break
        try:
            problem = parse_proofwriter_record(record)
        except ValueError:
            continue
        sample = encode_pw_natural_language(record, tokenizer, rng)
        pending_samples.append(sample)
        pending_problems.append(problem)
        pending_records.append(record)
        if len(pending_samples) >= EVAL_BATCH_SIZE:
            flush()
    flush()
    return {
        "accuracy": correct / max(total, 1),
        "solver_accuracy": solver_correct / max(total, 1),
        "extraction_accuracy": extraction_correct / max(extraction_total, 1),
        "count": total,
        "by_label": {
            label: {
                "accuracy": stats["correct"] / max(stats["total"], 1),
                "count": stats["total"],
            }
            for label, stats in by_label.items()
        },
        "by_depth": {
            str(depth): {
                "accuracy": stats["correct"] / max(stats["total"], 1),
                "count": stats["total"],
            }
            for depth, stats in sorted(by_depth.items())
        },
    }


@torch.no_grad()
def evaluate_synthetic(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    max_records: int = 500,
    max_depth: int = 3,
    desc: str | None = None,
) -> dict[str, Any]:
    """Evaluate on freshly generated synthetic template problems."""
    maybe_empty_cache()
    model.to(device)
    model.eval()
    rng = random.Random(9999)
    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    label_token_tensor = torch.tensor(
        [label_token_ids[label] for label in LABELS], dtype=torch.long, device=device,
    )
    engine = HornClauseEngine()
    source = SyntheticHornClauseSource(seed=9999, max_depth=max_depth, max_entities=6, max_rules=4)
    ep_layer = getattr(model, "ep_layer", None)

    correct = 0
    total = 0
    extraction_correct = 0
    extraction_total = 0
    by_label = {label: {"correct": 0, "total": 0} for label in LABELS}
    by_depth: dict[int, dict[str, int]] = {}
    pending_samples: list[dict[str, Any]] = []
    pending_problems: list[PWProblem] = []
    pending_records: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal correct, total, extraction_correct, extraction_total
        if not pending_samples:
            return
        batch = build_eval_batch(tokenizer, pending_samples, pending_problems)
        batch = move_nli_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        pred_positions = batch["prediction_positions"][:, 0]
        rows = torch.arange(pred_positions.shape[0], device=device)
        answer_logits = outputs.logits[rows, pred_positions][:, label_token_tensor]
        pred_indices = answer_logits.argmax(dim=-1).tolist()

        extracted_answers = ep_layer.last_answers if ep_layer is not None else {}

        for idx, pred_idx in enumerate(pred_indices):
            record = pending_records[idx]
            true_label = {"True": "Yes", "False": "No"}.get(record["answer"], record["answer"])
            pred_label = LABELS[pred_idx]
            if pred_label == true_label:
                correct += 1
                by_label[true_label]["correct"] += 1
            by_label[true_label]["total"] += 1
            depth_val = record.get("depth")
            depth = int(depth_val) if depth_val is not None else -1
            if depth not in by_depth:
                by_depth[depth] = {"correct": 0, "total": 0}
            by_depth[depth]["total"] += 1
            if pred_label == true_label:
                by_depth[depth]["correct"] += 1
            if idx in extracted_answers:
                extracted_answer_idx = extracted_answers[idx][0]
                raw_oracle = engine.solve(pending_problems[idx])
                oracle_label = {"True": "Yes", "False": "No"}.get(raw_oracle, raw_oracle)
                extraction_total += 1
                if LABELS[extracted_answer_idx] == oracle_label:
                    extraction_correct += 1
        total += len(pending_records)
        pending_samples.clear()
        pending_problems.clear()
        pending_records.clear()

    generated = 0
    while generated < max_records:
        record = source.sample(rng)
        problem = record["_problem"]
        sample = encode_pw_natural_language(record, tokenizer, rng)
        pending_samples.append(sample)
        pending_problems.append(problem)
        pending_records.append(record)
        generated += 1
        if len(pending_samples) >= EVAL_BATCH_SIZE:
            flush()
    flush()
    return {
        "accuracy": correct / max(total, 1),
        "extraction_accuracy": extraction_correct / max(extraction_total, 1),
        "count": total,
        "by_label": {
            label: {
                "accuracy": stats["correct"] / max(stats["total"], 1),
                "count": stats["total"],
            }
            for label, stats in by_label.items()
        },
        "by_depth": {
            str(depth): {
                "accuracy": stats["correct"] / max(stats["total"], 1),
                "count": stats["total"],
            }
            for depth, stats in sorted(by_depth.items())
        },
    }


def train_phase(
    model: nn.Module,
    generator: CurriculumPWBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    total_steps: int,
    batch_size: int,
    lm_lr: float,
    interface_lr: float | None,
    warmup_steps: int,
    eval_every: int,
    phase_name: str,
    hybrid: bool,
    val_probe_records: int,
    results_dir: Path,
    phase_number: int = 1,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
    grad_accum: int = 1,
    # Curriculum controls
    depth_stages: list[int] | None = None,
    synthetic_start: float | None = None,
    synthetic_end: float | None = None,
    known_gate_pos_weight: float = 1.0,
) -> None:
    model.to(device)
    maybe_empty_cache()
    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    if hybrid and isinstance(model, HornClauseHybridLlama):
        model.set_label_tokens(label_token_ids)
        model.freeze_middle_layers()
        interface_params, base_params = hybrid_param_groups(model)
        trainable = base_params + interface_params
        optimizer = AdamW(
            [
                {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
                {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    else:
        trainable = [param for param in model.parameters() if param.requires_grad]
        optimizer = AdamW(
            trainable, lr=lm_lr, betas=(0.9, 0.999),
            weight_decay=0.01, fused=torch.cuda.is_available(),
        )
        interface_params = []

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def interface_schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        return 1.0

    if hybrid and interface_params:
        scheduler = LambdaLR(optimizer, [schedule, interface_schedule])
    else:
        scheduler = LambdaLR(optimizer, schedule)
    metrics_path = results_dir / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    # Depth staging setup
    if depth_stages and generator is not None:
        steps_per_stage = total_steps // len(depth_stages)

    for step in range(1, total_steps + 1):
        model.train()

        # Curriculum: update depth stage
        if depth_stages and generator is not None:
            stage_idx = min((step - 1) // steps_per_stage, len(depth_stages) - 1)
            generator.set_max_depth(depth_stages[stage_idx])

        # Curriculum: update synthetic fraction
        if synthetic_start is not None and synthetic_end is not None and generator is not None:
            frac = synthetic_start + (synthetic_end - synthetic_start) * (step / total_steps)
            generator.set_synthetic_fraction(frac)

        # Gradient accumulation
        if step % grad_accum == 1 or grad_accum == 1:
            optimizer.zero_grad(set_to_none=True)

        batch = move_nli_batch(generator.next_batch(batch_size), device)

        if hybrid and isinstance(model, HornClauseHybridLlama):
            model.ep_layer.beta = get_beta(phase_number, step, total_steps)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            pw_loss = torch.tensor(0.0, device=device)
            soft_loss = torch.tensor(0.0, device=device)
            fact_loss = torch.tensor(0.0, device=device)
            query_loss = torch.tensor(0.0, device=device)
            attn_loss = torch.tensor(0.0, device=device)
            rule_loss = torch.tensor(0.0, device=device)
            if hybrid and isinstance(model, HornClauseHybridLlama):
                pw_loss = pw_focus_loss(outputs.logits, batch)
                if phase_number in (2, 3, 4):
                    soft_loss = model.ep_layer.soft_answer_loss(batch.get("_oracle_answers", {}))
                else:
                    soft_loss = model.ep_layer.text_answer_loss(batch.get("_text_answers", {}))
                _fact_targets = batch.get("_oracle_fact_targets", {})
                if not _fact_targets:
                    _fact_targets = batch.get("_oracle_tt_targets", {})
                fact_loss = model.ep_layer.fact_classification_loss(
                    _fact_targets, pos_weight=known_gate_pos_weight,
                )
                query_loss = model.ep_layer.query_classification_loss(batch.get("_query_targets", {}))
                attn_loss = model.ep_layer.attention_supervision_loss(
                    batch.get("_oracle_tt_targets", {}),
                    batch.get("_predicate_positions", {}),
                )
                rule_loss = model.ep_layer.rule_classification_loss(batch.get("_oracle_rule_targets", {}))
            loss = (main_loss + pw_loss + 2.0 * soft_loss + 5.0 * fact_loss + 5.0 * query_loss + 5.0 * attn_loss + 5.0 * rule_loss) / grad_accum

        if hybrid and isinstance(model, HornClauseHybridLlama):
            iface_only = torch.tensor(0.0, device=device)
            if soft_loss.requires_grad:
                iface_only = iface_only + 2.0 * soft_loss
            if fact_loss.requires_grad:
                iface_only = iface_only + 5.0 * fact_loss
            if query_loss.requires_grad:
                iface_only = iface_only + 5.0 * query_loss
            if attn_loss.requires_grad:
                iface_only = iface_only + 5.0 * attn_loss
            if rule_loss.requires_grad:
                iface_only = iface_only + 5.0 * rule_loss
            iface_only = iface_only / grad_accum
            retain = bool(iface_only.requires_grad)
            main_scaled = main_loss / grad_accum
            main_grads = torch.autograd.grad(main_scaled, trainable, retain_graph=retain, allow_unused=True)
            for param, grad in zip(trainable, main_grads):
                if grad is None:
                    continue
                if param.grad is None:
                    param.grad = grad
                else:
                    param.grad.add_(grad)
            if iface_only.requires_grad:
                iface_grads = torch.autograd.grad(iface_only, interface_params, allow_unused=True)
                for param, grad in zip(interface_params, iface_grads):
                    if grad is None:
                        continue
                    if param.grad is None:
                        param.grad = grad
                    else:
                        param.grad.add_(grad)
        else:
            loss.backward()

        if step % grad_accum == 0 or step == total_steps:
            if hybrid and isinstance(model, HornClauseHybridLlama):
                if interface_params:
                    torch.nn.utils.clip_grad_norm_(interface_params, max_norm=5.0)
                if base_params:
                    torch.nn.utils.clip_grad_norm_(base_params, max_norm=1.0)
            else:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()

        lrs = scheduler.get_last_lr()
        unscaled_loss = loss.item() * grad_accum
        record = {
            "step": step,
            "loss": float(unscaled_loss),
            "lm_loss": float(main_loss.item()),
            "pw_loss": float(pw_loss.item()),
            "soft_loss": float(soft_loss.item()),
            "fact_loss": float(fact_loss.item()),
            "query_loss": float(query_loss.item()),
            "attn_loss": float(attn_loss.item()),
            "rule_loss": float(rule_loss.item()),
            "beta": float(model.ep_layer.beta) if hybrid and isinstance(model, HornClauseHybridLlama) else 0.0,
            "lm_lr": float(lrs[0]),
            "interface_lr": float(lrs[-1]),
        }
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(results_dir)
        if step % log_every == 0 or step == 1:
            answer_info = ""
            if hybrid and isinstance(model, HornClauseHybridLlama) and model.ep_layer.last_answers:
                n_a = len(model.ep_layer.last_answers)
                answer_info = f" pw_samples={n_a}"
            print(
                f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"pw={record['pw_loss']:.4f} soft={record['soft_loss']:.4f} "
                f"fact={record['fact_loss']:.4f} query={record['query_loss']:.4f} "
                f"attn={record['attn_loss']:.4f} rule={record['rule_loss']:.4f}"
                f"{answer_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            real_probe = evaluate_proofwriter(
                model, tokenizer, device, split="validation",
                max_records=val_probe_records, desc=f"{phase_name}_real",
            )
            synth_probe = evaluate_synthetic(
                model, tokenizer, device,
                max_records=min(val_probe_records, 500),
                max_depth=3,
                desc=f"{phase_name}_synth",
            )
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            real_label_str = " ".join(
                f"{label}={real_probe['by_label'][label]['accuracy']:.2f}({real_probe['by_label'][label]['count']})"
                for label in LABELS
            )
            print(
                f"  [EVAL step {step}] real_acc={real_probe['accuracy']:.3f} "
                f"synth_acc={synth_probe['accuracy']:.3f} "
                f"real_extract={real_probe['extraction_accuracy']:.3f} "
                f"synth_extract={synth_probe['extraction_accuracy']:.3f} "
                f"solver={real_probe['solver_accuracy']:.3f} ppl={ppl:.2f} | {real_label_str}",
                flush=True,
            )
            append_jsonl(
                results_dir / phase_name / "eval_probe.jsonl",
                {
                    "step": step,
                    "wp_train": real_probe["accuracy"],
                    "synth_train": synth_probe["accuracy"],
                    "wp_extraction": real_probe["extraction_accuracy"],
                    "synth_extraction_accuracy": synth_probe["extraction_accuracy"],
                    "solver_accuracy": real_probe["solver_accuracy"],
                    "ppl": ppl,
                    "real_by_label": real_probe["by_label"],
                    "synth_by_label": synth_probe["by_label"],
                    "real_by_depth": real_probe.get("by_depth", {}),
                    "synth_by_depth": synth_probe.get("by_depth", {}),
                },
            )
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, accuracy=real_probe["accuracy"])
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    break
            plot_training_summary(results_dir)


def verify_engine(max_records: int = 200) -> float:
    engine = HornClauseEngine()
    records = load_proofwriter_records("validation", max_records=max_records)
    correct = 0
    for record in records:
        problem = parse_proofwriter_record(record)
        if engine.solve(problem) == record["answer"]:
            correct += 1
    return correct / max(len(records), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Llama 3.2-1B + HornClauseEngine on ProofWriter.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_llama_horn_clause.yaml")
    parser.add_argument("--seed", type=int, default=None)
    raw_args = parser.parse_args()

    cfg = load_config(raw_args.config, {"seed": raw_args.seed})
    global PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)

    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    p4 = cfg.get("phase4", {})
    p5 = cfg.get("phase5", {})
    data_cfg = cfg.get("data", {})
    paths_cfg = cfg.get("paths", {})

    results_dir_override = paths_cfg.get("results_dir")
    if results_dir_override:
        results_dir = Path(results_dir_override)
        if not results_dir.is_absolute():
            results_dir = REPO_ROOT / results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
    else:
        results_dir = timestamped_results_dir("llama_horn_clause")
    setup_log_tee(results_dir)
    models_dir = Path(paths_cfg.get("models_dir", str(DEFAULT_MODELS_DIR)))
    if not models_dir.is_absolute():
        models_dir = REPO_ROOT / models_dir

    seed = cfg.get("seed", 2026)
    setup_environment()
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_llama_tokenizer()

    models_dir.mkdir(parents=True, exist_ok=True)
    val_probe_records = data_cfg.get("val_probe_records", 5000)
    log_every = cfg.get("log_every", 100)
    known_gate_pos_weight = cfg.get("known_gate_pos_weight", 1.0)

    print("=== Verifying HornClauseEngine ===")
    engine_acc = verify_engine(data_cfg.get("verify_max_records", 200))
    print(f"  Engine accuracy on validation records: {engine_acc:.3f}")

    print("\n=== Loading language data ===")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", tokenizer_name="llama")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name="llama")

    # ---------- Phase 1: Baseline Llama ----------
    phase1_ckpt = models_dir / "phase1_baseline.pt"
    # Skip phase 1 if any later checkpoint exists (previous phases consumed it)
    any_later_ckpt = any((models_dir / f).exists() for f in [
        "phase2_synthetic.pt", "phase3_depth_ramp.pt",
        "phase4_real_ramp.pt", "phase5_final.pt",
    ])
    if not phase1_ckpt.exists() and not any_later_ckpt:
        print("\n=== Phase 1: Baseline Llama on ProofWriter + WikiText ===")
        baseline = BaselineLlamaNLI()
        gen1 = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 11,
        )
        gen1.set_synthetic_fraction(0.0)
        gen1.set_target_fraction(p1.get("target_fraction", 0.20))
        train_phase(
            model=baseline,
            generator=gen1,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p1.get("total_steps", 3000),
            batch_size=p1.get("batch_size", 16),
            lm_lr=p1.get("lm_lr", 1e-5),
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 300),
            eval_every=p1.get("eval_every", 300),
            phase_name="phase1",
            hybrid=False,
            val_probe_records=val_probe_records,
            results_dir=results_dir,
            patience_steps=p1.get("patience_steps"),
            checkpoint_path=phase1_ckpt,
            log_every=log_every,
            grad_accum=p1.get("grad_accum", 4),
        )
        baseline.save_checkpoint(phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
        del baseline
        maybe_empty_cache()
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    # ---------- Phase 2: Synthetic depth-0 with oracle supervision ----------
    extract_layer = cfg.get("extract_layer", 4)
    infer_layer = cfg.get("infer_layer", 15)

    phase2_ckpt = models_dir / "phase2_synthetic.pt"
    any_later_p2 = any((models_dir / f).exists() for f in [
        "phase3_depth_ramp.pt", "phase4_real_ramp.pt", "phase5_final.pt",
    ])
    if not phase2_ckpt.exists() and not any_later_p2:
        print("\n=== Phase 2: Hybrid Llama + HornClause (synthetic depth-0) ===")
        hybrid = HornClauseHybridLlama(extract_layer=extract_layer, infer_layer=infer_layer)
        hybrid.load_baseline_checkpoint(phase1_ckpt)
        hybrid.to(device)

        gen2 = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 22,
        )
        gen2.set_synthetic_fraction(1.0)
        gen2.set_max_depth(p2.get("max_depth", 0))
        gen2.set_target_fraction(p2.get("target_fraction", 0.50))

        train_phase(
            model=hybrid,
            generator=gen2,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p2.get("total_steps", 3000),
            batch_size=p2.get("batch_size", 16),
            lm_lr=p2.get("lm_lr", 1e-6),
            interface_lr=p2.get("interface_lr", 1e-3),
            warmup_steps=p2.get("warmup_steps", 100),
            eval_every=p2.get("eval_every", 200),
            phase_name="phase2",
            hybrid=True,
            val_probe_records=val_probe_records,
            results_dir=results_dir,
            phase_number=2,
            patience_steps=p2.get("patience_steps"),
            checkpoint_path=phase2_ckpt,
            log_every=log_every,
            grad_accum=p2.get("grad_accum", 4),
            known_gate_pos_weight=known_gate_pos_weight,
        )
        hybrid.save_checkpoint(phase2_ckpt)
        print(f"  Phase 2 checkpoint saved to {phase2_ckpt}")
        # Free disk: delete phase1 checkpoint (no longer needed)
        if phase1_ckpt.exists():
            phase1_ckpt.unlink()
            print(f"  Deleted {phase1_ckpt} to free disk space")
        del hybrid
        maybe_empty_cache()
    else:
        print(f"\n=== Phase 2 checkpoint found at {phase2_ckpt}, skipping ===")

    # Free disk: delete phase1 checkpoint if phase2 exists
    if phase2_ckpt.exists() and phase1_ckpt.exists():
        phase1_ckpt.unlink()
        print(f"  Deleted {phase1_ckpt} to free disk space")

    # ---------- Phase 3: Depth ramp (synthetic, depth 0→3) ----------
    phase3_ckpt = models_dir / "phase3_depth_ramp.pt"
    any_later_p3 = any((models_dir / f).exists() for f in [
        "phase4_real_ramp.pt", "phase5_final.pt",
    ])
    if not phase3_ckpt.exists() and not any_later_p3:
        print("\n=== Phase 3: Depth ramp (synthetic, staged) ===")
        hybrid = HornClauseHybridLlama(extract_layer=extract_layer, infer_layer=infer_layer)
        hybrid.load_checkpoint(phase2_ckpt)
        # Free disk immediately after loading — checkpoint is in GPU memory now
        if phase2_ckpt.exists():
            phase2_ckpt.unlink()
            print(f"  Deleted {phase2_ckpt} to free disk space before training")
        hybrid.ep_layer.enable_hard_rules = True
        hybrid.to(device)

        gen3 = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 33,
        )
        gen3.set_synthetic_fraction(1.0)
        gen3.set_target_fraction(p3.get("target_fraction", 0.50))

        depth_stages = p3.get("depth_stages", [0, 1, 2, 3, 3])
        train_phase(
            model=hybrid,
            generator=gen3,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p3.get("total_steps", 5000),
            batch_size=p3.get("batch_size", 16),
            lm_lr=p3.get("lm_lr", 1e-6),
            interface_lr=p3.get("interface_lr", 1e-3),
            warmup_steps=p3.get("warmup_steps", 100),
            eval_every=p3.get("eval_every", 200),
            phase_name="phase3",
            hybrid=True,
            val_probe_records=val_probe_records,
            results_dir=results_dir,
            phase_number=3,
            patience_steps=p3.get("patience_steps"),
            checkpoint_path=phase3_ckpt,
            log_every=log_every,
            grad_accum=p3.get("grad_accum", 4),
            depth_stages=depth_stages,
            known_gate_pos_weight=p3.get("known_gate_pos_weight", known_gate_pos_weight),
        )
        hybrid.save_checkpoint(phase3_ckpt)
        print(f"  Phase 3 checkpoint saved to {phase3_ckpt}")
        if phase2_ckpt.exists():
            phase2_ckpt.unlink()
            print(f"  Deleted {phase2_ckpt} to free disk space")
        del hybrid
        maybe_empty_cache()
    else:
        print(f"\n=== Phase 3 checkpoint found at {phase3_ckpt}, skipping ===")

    if phase3_ckpt.exists() and phase2_ckpt.exists():
        phase2_ckpt.unlink()
        print(f"  Deleted {phase2_ckpt} to free disk space")

    # ---------- Phase 4: Real data ramp-in ----------
    phase4_ckpt = models_dir / "phase4_real_ramp.pt"
    phase5_exists = (models_dir / "phase5_final.pt").exists()
    if not phase4_ckpt.exists() and not phase5_exists:
        print("\n=== Phase 4: Real data ramp-in ===")
        hybrid = HornClauseHybridLlama(extract_layer=extract_layer, infer_layer=infer_layer)
        hybrid.load_checkpoint(phase3_ckpt)
        if phase3_ckpt.exists():
            phase3_ckpt.unlink()
            print(f"  Deleted {phase3_ckpt} to free disk space before training")
        hybrid.ep_layer.enable_hard_rules = True
        hybrid.to(device)

        gen4 = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 44,
        )
        gen4.set_target_fraction(p4.get("target_fraction", 0.50))

        train_phase(
            model=hybrid,
            generator=gen4,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p4.get("total_steps", 5000),
            batch_size=p4.get("batch_size", 16),
            lm_lr=p4.get("lm_lr", 5e-7),
            interface_lr=p4.get("interface_lr", 5e-4),
            warmup_steps=p4.get("warmup_steps", 100),
            eval_every=p4.get("eval_every", 200),
            phase_name="phase4",
            hybrid=True,
            val_probe_records=val_probe_records,
            results_dir=results_dir,
            phase_number=4,
            patience_steps=p4.get("patience_steps"),
            checkpoint_path=phase4_ckpt,
            log_every=log_every,
            grad_accum=p4.get("grad_accum", 4),
            synthetic_start=p4.get("synthetic_start", 0.70),
            synthetic_end=p4.get("synthetic_end", 0.30),
            known_gate_pos_weight=p4.get("known_gate_pos_weight", known_gate_pos_weight),
        )
        hybrid.save_checkpoint(phase4_ckpt)
        print(f"  Phase 4 checkpoint saved to {phase4_ckpt}")
        if phase3_ckpt.exists():
            phase3_ckpt.unlink()
            print(f"  Deleted {phase3_ckpt} to free disk space")
        del hybrid
        maybe_empty_cache()
    else:
        print(f"\n=== Phase 4 checkpoint found at {phase4_ckpt}, skipping ===")

    if phase4_ckpt.exists() and phase3_ckpt.exists():
        phase3_ckpt.unlink()
        print(f"  Deleted {phase3_ckpt} to free disk space")

    # ---------- Phase 5: Self-supervised on real data ----------
    phase5_ckpt = models_dir / "phase5_final.pt"
    print("\n=== Phase 5: Self-supervised on real ProofWriter ===")
    hybrid = HornClauseHybridLlama(extract_layer=extract_layer, infer_layer=infer_layer)
    hybrid.load_checkpoint(phase4_ckpt)
    if phase4_ckpt.exists():
        phase4_ckpt.unlink()
        print(f"  Deleted {phase4_ckpt} to free disk space before training")
    hybrid.ep_layer.enable_hard_rules = True
    hybrid.to(device)

    gen5 = CurriculumPWBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        seed=seed + 55,
    )
    gen5.set_synthetic_fraction(0.0)
    gen5.set_target_fraction(p5.get("target_fraction", 0.50))

    train_phase(
        model=hybrid,
        generator=gen5,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=p5.get("total_steps", 3000),
        batch_size=p5.get("batch_size", 16),
        lm_lr=p5.get("lm_lr", 5e-7),
        interface_lr=p5.get("interface_lr", 5e-4),
        warmup_steps=p5.get("warmup_steps", 100),
        eval_every=p5.get("eval_every", 200),
        phase_name="phase5",
        hybrid=True,
        val_probe_records=val_probe_records,
        results_dir=results_dir,
        phase_number=5,
        patience_steps=p5.get("patience_steps"),
        checkpoint_path=phase5_ckpt,
        log_every=log_every,
        grad_accum=p5.get("grad_accum", 4),
        known_gate_pos_weight=p5.get("known_gate_pos_weight", known_gate_pos_weight),
    )
    hybrid.save_checkpoint(phase5_ckpt)
    if phase4_ckpt.exists():
        phase4_ckpt.unlink()
        print(f"  Deleted {phase4_ckpt} to free disk space")

    # ---------- Final Evaluation ----------
    print("\n=== Final Evaluation ===")

    val_real = evaluate_proofwriter(hybrid, tokenizer, device, split="validation", desc="final_val_real")
    test_real = evaluate_proofwriter(hybrid, tokenizer, device, split="test", desc="final_test_real")
    val_synth = evaluate_synthetic(hybrid, tokenizer, device, max_records=1000, max_depth=3, desc="final_val_synth")
    ppl_after = evaluate_perplexity(hybrid, lang_val, device)

    print(f"  Real ProofWriter (validation): {val_real['accuracy']:.3f} (extract: {val_real['extraction_accuracy']:.3f})")
    print(f"  Real ProofWriter (test):       {test_real['accuracy']:.3f} (extract: {test_real['extraction_accuracy']:.3f})")
    print(f"  Synthetic templates:           {val_synth['accuracy']:.3f} (extract: {val_synth['extraction_accuracy']:.3f})")
    print(f"  Final perplexity:              {ppl_after:.2f}")
    print(f"\n  Real ProofWriter by label (validation):")
    for label, stats in val_real["by_label"].items():
        print(f"    {label}: {stats['accuracy']:.3f} ({stats['count']} samples)")
    print(f"\n  Synthetic by label:")
    for label, stats in val_synth["by_label"].items():
        print(f"    {label}: {stats['accuracy']:.3f} ({stats['count']} samples)")

    summary = {
        "engine_accuracy": engine_acc,
        "proofwriter_validation": val_real,
        "proofwriter_test": test_real,
        "synth_validation": val_synth,
        "perplexity_after": ppl_after,
        "phase5_checkpoint": str(phase5_ckpt),
    }
    results_path = results_dir / "final_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(results_dir)


if __name__ == "__main__":
    main()
