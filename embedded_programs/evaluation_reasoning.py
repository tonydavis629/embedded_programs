"""Shared reasoning (ProofWriter / Horn clause) evaluation functions.

Extracted from scripts/train/qwen_horn_clause/train_qwen_horn_clause.py so that
benchmark scripts can reuse the same evaluation logic.

For baseline models, ep_layer is None so extraction/solver probes return 0 —
only text-based NLI accuracy is reported.
"""
import math
import random
from typing import Any

import torch
import torch.nn as nn

from embedded_programs.constants import DTYPE
from embedded_programs.data.proofwriter import (
    PWProblem,
    iter_proofwriter_records,
    parse_proofwriter_record,
)
from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.data.nli import move_nli_batch
from embedded_programs.data.proofwriter_curriculum import (
    build_language_only_batch,
    build_eval_batch,
    encode_pw_natural_language,
    LABELS,
    _ANSWER_TEXT,
)
from embedded_programs.data.synthetic_horn_clause import SyntheticHornClauseSource

EVAL_BATCH_SIZE = 48


def maybe_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    """Evaluate language model perplexity on held-out chunks."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start : start + EVAL_BATCH_SIZE]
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
    """Evaluate on real ProofWriter data.

    For baseline models (no ep_layer), extraction_accuracy and solver_accuracy
    are still computed but extraction_accuracy will be 0 since there are no
    extracted answers.
    """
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
            true_label = _ANSWER_TEXT.get(record["answer"], record["answer"])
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
            if engine.solve(pending_problems[idx]) == true_label:
                solver_correct += 1
            if idx in extracted_answers:
                extracted_answer_idx = extracted_answers[idx][0]
                oracle_label = engine.solve(pending_problems[idx])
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
    source = SyntheticHornClauseSource(
        seed=9999, max_depth=max_depth, max_entities=6, max_rules=4,
        distractor_prob=0.3,
    )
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
            true_label = _ANSWER_TEXT.get(record["answer"], record["answer"])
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
                oracle_label = engine.solve(pending_problems[idx])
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
