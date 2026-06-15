"""
2-phase training script for the BCP hybrid model on ProofWriter and FOLIO.

Phase 1 trains a baseline GPT-2 on WikiText language modeling mixed with
ProofWriter NLI examples.  Phase 2 fine-tunes the hybrid GPT-2 + BCPEngine
model, where the embedded program layer performs Boolean constraint propagation
over entity and predicate slots extracted dynamically from natural-language
context.  Unlike the fixed-vocabulary FOL variant, entity and predicate
identities are read from each problem's context at inference time.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from embedded_programs.config_loader import load_config
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.data.proofwriter import (
    PROOFWRITER_ROOT,
    iter_proofwriter_records,
    load_proofwriter_records,
    parse_proofwriter_record,
    solve_problem,
)
from embedded_programs.data.proofwriter_to_reasoning import pw_to_reasoning
from embedded_programs.data.folio_fol_parser import folio_to_reasoning
from embedded_programs.data.reasoning import ReasoningProblem
from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine, MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.bcp_program import NLIReasoningProgram, GPT2BlockWithBCP
from embedded_programs.models.baseline import BaselineGPT2LM
from embedded_programs.models.reasoning.bcp_model import BCPHybridGPT2
from embedded_programs.data.nli import (
    NLI_NORMALIZED_ROOT,
    NLIDataEncoder,
    build_nli_language_example,
    collate_nli_examples,
    move_nli_batch,
)
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

SEQ_LEN = 256
GPT2_DIM = 768
DTYPE = torch.bfloat16
LAYER_INDEX = 6
EVAL_BATCH_SIZE = 64

MAX_ENTITY_MENTIONS = 24
MAX_PRED_MENTIONS = 16

LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()
MODELS_DIR = Path("/home/data/models/embedded_programs/bcp")
FOLIO_ROOT = NLI_NORMALIZED_ROOT / "folio"


class JsonlRandomAccess:
    def __init__(self, path: Path, max_records: int | None = None):
        self.path = path
        self.max_records = max_records
        self.offsets = self._build_offsets()

    def _build_offsets(self) -> list[int]:
        offsets: list[int] = []
        with self.path.open("rb") as handle:
            while True:
                if self.max_records is not None and len(offsets) >= self.max_records:
                    break
                pos = handle.tell()
                line = handle.readline()
                if not line:
                    break
                offsets.append(pos)
        return offsets

    def __len__(self) -> int:
        return len(self.offsets)

    def get(self, index: int) -> dict[str, Any]:
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            return json.loads(handle.readline().decode("utf-8"))

    def sample(self, rng: random.Random) -> dict[str, Any]:
        return self.get(rng.randrange(len(self.offsets)))


def maybe_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ReasoningDataEncoder:
    def __init__(self, tokenizer: GPT2TokenizerFast, max_seq_len: int = SEQ_LEN):
        self.base_encoder = NLIDataEncoder(tokenizer, max_seq_len)
        self.tokenizer = tokenizer

    def build_sample(self, record: dict[str, Any], problem: ReasoningProblem | None = None) -> dict[str, Any]:
        sample = self.base_encoder.build_sample(record)
        sample["_problem"] = problem

        if problem is not None:
            ent_positions, ent_ids = self._locate_entities(record, sample, problem)
            pred_positions, pred_ids = self._locate_predicates(record, sample, problem)
        else:
            ent_positions = [-1] * MAX_ENTITY_MENTIONS
            ent_ids = [-1] * MAX_ENTITY_MENTIONS
            pred_positions = [-1] * MAX_PRED_MENTIONS
            pred_ids = [-1] * MAX_PRED_MENTIONS

        sample["entity_positions"] = ent_positions
        sample["entity_ids"] = ent_ids
        sample["predicate_positions"] = pred_positions
        sample["predicate_ids"] = pred_ids
        return sample

    def _locate_entities(
        self,
        record: dict[str, Any],
        sample: dict[str, Any],
        problem: ReasoningProblem,
    ) -> tuple[list[int], list[int]]:
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        entity_positions: list[int] = []
        entity_ids: list[int] = []
        for eidx, entity in enumerate(problem.entities):
            if eidx >= MAX_ENTITY_SLOTS:
                break
            ent_tokens = self.tokenizer.encode(entity, add_special_tokens=False)
            if not ent_tokens:
                continue
            for i in range(seq_len - len(ent_tokens) + 1):
                if input_ids[i:i + len(ent_tokens)] == ent_tokens:
                    tok_pos = i + len(ent_tokens) - 1
                    if len(entity_positions) < MAX_ENTITY_MENTIONS:
                        entity_positions.append(tok_pos)
                        entity_ids.append(eidx)

        while len(entity_positions) < MAX_ENTITY_MENTIONS:
            entity_positions.append(-1)
            entity_ids.append(-1)
        return entity_positions[:MAX_ENTITY_MENTIONS], entity_ids[:MAX_ENTITY_MENTIONS]

    def _locate_predicates(
        self,
        record: dict[str, Any],
        sample: dict[str, Any],
        problem: ReasoningProblem,
    ) -> tuple[list[int], list[int]]:
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        pred_positions: list[int] = []
        pred_ids: list[int] = []

        unique_preds: list[str] = []
        seen: set[str] = set()
        for (sk, _) in problem.variables:
            base = sk.split(":", 1)[-1] if ":" in sk else sk
            if base not in seen:
                seen.add(base)
                unique_preds.append(base)

        for pidx, pred in enumerate(unique_preds):
            if pidx >= MAX_PRED_SLOTS:
                break
            pred_tokens = self.tokenizer.encode(pred, add_special_tokens=False)
            if not pred_tokens:
                continue
            for i in range(seq_len - len(pred_tokens) + 1):
                if input_ids[i:i + len(pred_tokens)] == pred_tokens:
                    tok_pos = i + len(pred_tokens) - 1
                    if len(pred_positions) < MAX_PRED_MENTIONS:
                        pred_positions.append(tok_pos)
                        pred_ids.append(pidx)

        while len(pred_positions) < MAX_PRED_MENTIONS:
            pred_positions.append(-1)
            pred_ids.append(-1)
        return pred_positions[:MAX_PRED_MENTIONS], pred_ids[:MAX_PRED_MENTIONS]


def collate_reasoning_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch = collate_nli_examples(examples)

    for key in ("entity_positions", "entity_ids", "predicate_positions", "predicate_ids"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)

    problems = {}
    for index, example in enumerate(examples):
        problem = example.get("_problem")
        if problem is not None and example["is_nli"]:
            problems[index] = problem
    batch["_problems"] = problems
    return batch


def build_language_only_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    batch_size, _ = input_ids.shape
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "prediction_positions": torch.full((batch_size, 1), -1, dtype=torch.long),
        "answer_token_ids": torch.full((batch_size, 1), -1, dtype=torch.long),
        "num_answer_tokens": torch.zeros(batch_size, dtype=torch.long),
        "depth": torch.full((batch_size,), -1, dtype=torch.long),
        "is_nli": torch.zeros(batch_size, dtype=torch.bool),
        "truncated_context": torch.zeros(batch_size, dtype=torch.bool),
        "truncated_question": torch.zeros(batch_size, dtype=torch.bool),
        "entity_positions": torch.full((batch_size, MAX_ENTITY_MENTIONS), -1, dtype=torch.long),
        "entity_ids": torch.full((batch_size, MAX_ENTITY_MENTIONS), -1, dtype=torch.long),
        "predicate_positions": torch.full((batch_size, MAX_PRED_MENTIONS), -1, dtype=torch.long),
        "predicate_ids": torch.full((batch_size, MAX_PRED_MENTIONS), -1, dtype=torch.long),
        "_meta": {
            "dataset": ["language"] * batch_size,
            "task_type": ["language_modeling"] * batch_size,
            "answer_space": ["none"] * batch_size,
            "record_id": ["language"] * batch_size,
        },
        "_problems": {},
    }


class MixedBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
        max_train_records: int | None = None,
        use_folio: bool = True,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = NLIDataEncoder(tokenizer)
        self.target_fraction = target_fraction
        self.pw_source = JsonlRandomAccess(PROOFWRITER_ROOT / "train.jsonl", max_records=max_train_records)
        self.folio_source = None
        folio_path = FOLIO_ROOT / "train.jsonl"
        if use_folio and folio_path.exists():
            self.folio_source = JsonlRandomAccess(folio_path, max_records=max_train_records)
        self.folio_prob = 0.15 if self.folio_source else 0.0
        self._oracle_engine = BCPEngine()

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.target_fraction:
                example = self._try_nli_example()
                if example is not None:
                    examples.append(example)
                else:
                    examples.append(self._language_example())
            else:
                examples.append(self._language_example())
        return collate_extraction_examples(examples)

    def _try_nli_example(self) -> dict[str, Any] | None:
        use_folio = self.folio_source and self.rng.random() < self.folio_prob
        for _ in range(10):
            try:
                if use_folio:
                    record = self.folio_source.sample(self.rng)
                    problem = folio_to_reasoning(record)
                    if problem is None:
                        use_folio = False
                        continue
                else:
                    record = self.pw_source.sample(self.rng)
                    pw = parse_proofwriter_record(record)
                    problem = pw_to_reasoning(pw)
                sample = self.encoder.build_sample(record)
                sample["_problem"] = problem
                oracle_answer = self._oracle_engine.solve(problem)
                sample["_oracle_answer"] = LABEL_TO_INDEX[oracle_answer]
                text_answer = record.get("answer")
                if text_answer in LABEL_TO_INDEX:
                    sample["_text_answer"] = LABEL_TO_INDEX[text_answer]
                if problem is not None:
                    entity_positions_for_slots = self._find_entity_positions(sample, problem)
                    sample["_entity_positions_for_slots"] = entity_positions_for_slots
                return sample
            except (ValueError, KeyError):
                continue
        return None

    def _find_entity_positions(self, sample: dict[str, Any], problem: ReasoningProblem) -> list[int]:
        """Find first token position for each entity in the problem."""
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        positions: list[int] = []
        for entity in problem.entities:
            # Entity names from the parser are lowercase; text uses title case
            ent_name = entity.title()
            ent_tokens = self.encoder.tokenizer.encode(ent_name, add_special_tokens=False)
            found = -1
            if ent_tokens:
                for i in range(seq_len - len(ent_tokens) + 1):
                    if input_ids[i:i + len(ent_tokens)] == ent_tokens:
                        found = i + len(ent_tokens) - 1
                        break
            positions.append(found)
        return positions

    def _language_example(self) -> dict[str, Any]:
        chunk = self.language_source.next_chunk()
        sample = build_nli_language_example(chunk)
        sample["_problem"] = None
        return sample


def collate_extraction_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate for extraction mode -- no position annotation tensors needed."""
    batch = collate_nli_examples(examples)
    problems = {}
    oracle_answers = {}
    text_answers = {}
    entity_positions_for_slots = {}
    for index, example in enumerate(examples):
        problem = example.get("_problem")
        if problem is not None and example["is_nli"]:
            problems[index] = problem
        oracle_answer = example.get("_oracle_answer")
        if oracle_answer is not None:
            oracle_answers[index] = oracle_answer
        text_answer = example.get("_text_answer")
        if text_answer is not None:
            text_answers[index] = text_answer
        ent_pos = example.get("_entity_positions_for_slots")
        if ent_pos is not None:
            entity_positions_for_slots[index] = ent_pos
    batch["_problems"] = problems
    batch["_oracle_answers"] = oracle_answers
    batch["_text_answers"] = text_answers
    batch["_entity_positions_for_slots"] = entity_positions_for_slots
    return batch


def focus_loss(logits: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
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


def hybrid_param_groups(model: BCPHybridGPT2):
    interface_markers = (
        "ep_layer.",
        "slot_encoder.",
        "soft_engine.",
    )
    iface, base = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(marker in name for marker in interface_markers):
            iface.append(param)
        else:
            base.append(param)
    return iface, base


def get_beta(phase: int, step: int, total_steps: int) -> float:
    if phase == 2:
        return 1.0 + (15.0 - 1.0) * min(step / max(total_steps, 1), 1.0)
    elif phase == 3:
        return 15.0 + (30.0 - 15.0) * min(step / max(total_steps, 1), 1.0)
    return 1.0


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


def build_eval_batch(
    tokenizer: GPT2TokenizerFast,
    samples: list[dict[str, Any]],
    problems: list[ReasoningProblem],
) -> dict[str, Any]:
    prompt_lengths = [sample["prediction_positions"][0] + 1 for sample in samples]
    max_len = max(prompt_lengths)
    input_rows: list[list[int]] = []
    attention_rows: list[list[int]] = []
    pred_positions: list[list[int]] = []
    for sample, prompt_len in zip(samples, prompt_lengths):
        prefix = sample["input_ids"][:prompt_len]
        pad = max_len - prompt_len
        input_rows.append(prefix + [tokenizer.pad_token_id] * pad)
        attention_rows.append([1] * prompt_len + [0] * pad)
        pred_positions.append([prompt_len - 1])

    batch: dict[str, Any] = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "labels": torch.full((len(samples), max_len), -100, dtype=torch.long),
        "program_mask": torch.zeros((len(samples), max_len), dtype=torch.long),
        "prediction_positions": torch.tensor(pred_positions, dtype=torch.long),
        "answer_token_ids": torch.full((len(samples), 1), -1, dtype=torch.long),
        "num_answer_tokens": torch.ones(len(samples), dtype=torch.long),
        "depth": torch.tensor([sample["depth"] for sample in samples], dtype=torch.long),
        "is_nli": torch.ones(len(samples), dtype=torch.bool),
        "truncated_context": torch.tensor([sample["truncated_context"] for sample in samples], dtype=torch.bool),
        "truncated_question": torch.tensor([sample["truncated_question"] for sample in samples], dtype=torch.bool),
        "entity_positions": torch.tensor([sample["entity_positions"] for sample in samples], dtype=torch.long),
        "entity_ids": torch.tensor([sample["entity_ids"] for sample in samples], dtype=torch.long),
        "predicate_positions": torch.tensor([sample["predicate_positions"] for sample in samples], dtype=torch.long),
        "predicate_ids": torch.tensor([sample["predicate_ids"] for sample in samples], dtype=torch.long),
        "_meta": {
            "dataset": [sample["dataset"] for sample in samples],
            "task_type": [sample["task_type"] for sample in samples],
            "answer_space": [sample["answer_space"] for sample in samples],
            "record_id": [sample["record_id"] for sample in samples],
        },
        "_problems": {idx: problem for idx, problem in enumerate(problems)},
    }
    return batch


@torch.no_grad()
def evaluate_proofwriter(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    split: str,
    max_records: int | None = None,
    desc: str | None = None,
) -> dict[str, Any]:
    maybe_empty_cache()
    model.to(device)
    model.eval()
    encoder = ReasoningDataEncoder(tokenizer)
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    label_token_tensor = torch.tensor([label_token_ids[label] for label in LABELS], dtype=torch.long, device=device)
    correct = 0
    total = 0
    solver_correct = 0
    engine = BCPEngine()
    by_label = {label: {"correct": 0, "total": 0} for label in LABELS}
    by_depth: dict[int, dict[str, int]] = {}
    pending_samples: list[dict[str, Any]] = []
    pending_problems: list[ReasoningProblem] = []
    pending_records: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal correct, total, solver_correct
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
        for idx, pred_idx in enumerate(pred_indices):
            record = pending_records[idx]
            true_label = record["answer"]
            pred_label = LABELS[pred_idx]
            if pred_label == true_label:
                correct += 1
                by_label[true_label]["correct"] += 1
            by_label[true_label]["total"] += 1
            depth = int(record["depth"]) if record.get("depth") is not None else -1
            if depth not in by_depth:
                by_depth[depth] = {"correct": 0, "total": 0}
            by_depth[depth]["total"] += 1
            if pred_label == true_label:
                by_depth[depth]["correct"] += 1
            if engine.solve(pending_problems[idx]) == true_label:
                solver_correct += 1
        total += len(pending_records)
        pending_samples.clear()
        pending_problems.clear()
        pending_records.clear()

    iterator = iter_proofwriter_records(split)
    progress = iterator
    for record in progress:
        if max_records is not None and total + len(pending_records) >= max_records:
            break
        try:
            pw = parse_proofwriter_record(record)
            problem = pw_to_reasoning(pw)
        except ValueError:
            continue
        sample = encoder.build_sample(record, problem)
        pending_samples.append(sample)
        pending_problems.append(problem)
        pending_records.append(record)
        if len(pending_samples) >= EVAL_BATCH_SIZE:
            flush()
    flush()
    return {
        "accuracy": correct / max(total, 1),
        "solver_accuracy": solver_correct / max(total, 1),
        "count": total,
        "by_label": {
            label: {"accuracy": stats["correct"] / max(stats["total"], 1), "count": stats["total"]}
            for label, stats in by_label.items()
        },
        "by_depth": {
            str(depth): {"accuracy": stats["correct"] / max(stats["total"], 1), "count": stats["total"]}
            for depth, stats in sorted(by_depth.items())
        },
    }


@torch.no_grad()
def evaluate_folio(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    max_records: int | None = None,
) -> dict[str, Any]:
    maybe_empty_cache()
    model.to(device)
    model.eval()
    from embedded_programs.data.nli import load_nli_records
    encoder = ReasoningDataEncoder(tokenizer)
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    label_token_tensor = torch.tensor([label_token_ids[label] for label in LABELS], dtype=torch.long, device=device)
    engine = BCPEngine()

    records = load_nli_records("validation", datasets=["folio"], max_records=max_records)
    correct = 0
    solver_correct = 0
    total = 0
    parsed = 0

    pending_samples: list[dict[str, Any]] = []
    pending_problems: list[ReasoningProblem] = []
    pending_records: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal correct, total, solver_correct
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
        for idx, pred_idx in enumerate(pred_indices):
            true_label = pending_records[idx]["answer"]
            pred_label = LABELS[pred_idx]
            if pred_label == true_label:
                correct += 1
            if engine.solve(pending_problems[idx]) == true_label:
                solver_correct += 1
        total += len(pending_records)
        pending_samples.clear()
        pending_problems.clear()
        pending_records.clear()

    for record in records:
        problem = folio_to_reasoning(record)
        if problem is None:
            continue
        parsed += 1
        sample = encoder.build_sample(record, problem)
        pending_samples.append(sample)
        pending_problems.append(problem)
        pending_records.append(record)
        if len(pending_samples) >= EVAL_BATCH_SIZE:
            flush()
    flush()

    return {
        "accuracy": correct / max(total, 1),
        "solver_accuracy": solver_correct / max(total, 1),
        "parsed": parsed,
        "total_records": len(records),
        "count": total,
    }


def train_phase(
    model: nn.Module,
    generator: MixedBatchGenerator,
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
    val_probe_records: int,
    phase_number: int = 1,
    early_stop: bool = False,
    early_stop_threshold: float = 1.0,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
) -> None:
    model.to(device)
    maybe_empty_cache()
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    if hybrid and isinstance(model, BCPHybridGPT2):
        model.set_label_tokens(label_token_ids)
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
        optimizer = AdamW(trainable, lr=lm_lr, betas=(0.9, 0.999), weight_decay=0.01, fused=torch.cuda.is_available())
        interface_params = []

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)
    metrics_path = RESULTS_DIR / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    for step in range(1, total_steps + 1):
        model.train()
        batch = move_nli_batch(generator.next_batch(batch_size), device)
        optimizer.zero_grad(set_to_none=True)
        if hybrid and isinstance(model, BCPHybridGPT2):
            model.ep_layer.beta = get_beta(phase_number, step, total_steps)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            nli_loss = torch.tensor(0.0, device=device)
            soft_loss = torch.tensor(0.0, device=device)
            entropy_loss = torch.tensor(0.0, device=device)
            slot_attn_loss = torch.tensor(0.0, device=device)
            if hybrid and isinstance(model, BCPHybridGPT2):
                nli_loss = focus_loss(outputs.logits, batch)
                if phase_number == 2:
                    soft_loss = model.ep_layer.soft_answer_loss(batch.get("_oracle_answers", {}))
                else:
                    soft_loss = model.ep_layer.text_answer_loss(batch.get("_text_answers", {}))
                entropy_loss = model.ep_layer.slot_entropy_loss()
                slot_attn_loss = model.ep_layer.slot_attention_loss(batch.get("_entity_positions_for_slots", {}))
            loss = main_loss + nli_loss + 2.0 * soft_loss + 1.0 * slot_attn_loss

        if hybrid and isinstance(model, BCPHybridGPT2):
            iface_only = torch.tensor(0.0, device=device)
            if nli_loss.requires_grad:
                iface_only = iface_only + nli_loss
            if soft_loss.requires_grad:
                iface_only = iface_only + 2.0 * soft_loss
            if entropy_loss.requires_grad:
                pass  # entropy_loss dropped — slot_attn_loss provides peaking signal
            if slot_attn_loss.requires_grad:
                iface_only = iface_only + 1.0 * slot_attn_loss
            retain = bool(iface_only.requires_grad)
            main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=retain, allow_unused=True)
            for param, grad in zip(trainable, main_grads):
                param.grad = grad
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

        optimizer.step()
        scheduler.step()
        lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()),
            "nli_loss": float(nli_loss.item()),
            "soft_loss": float(soft_loss.item()),
            "entropy_loss": float(entropy_loss.item()),
            "slot_attn_loss": float(slot_attn_loss.item()),
            "beta": float(model.ep_layer.beta) if hybrid and isinstance(model, BCPHybridGPT2) else 0.0,
            "lm_lr": float(lrs[0]),
            "interface_lr": float(lrs[-1]),
        }
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)
        if step % log_every == 0 or step == 1:
            answer_info = ""
            if hybrid and isinstance(model, BCPHybridGPT2) and model.ep_layer.last_answers:
                n_a = len(model.ep_layer.last_answers)
                answer_info = f" nli_samples={n_a}"
            print(
                f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"nli={record['nli_loss']:.4f} soft={record['soft_loss']:.4f} slot={record['slot_attn_loss']:.4f}"
                f"{answer_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            probe = evaluate_proofwriter(
                model, tokenizer, device, split="validation",
                max_records=val_probe_records, desc=f"{phase_name}_probe",
            )
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            print(
                f"  [EVAL step {step}] accuracy={probe['accuracy']:.3f} "
                f"solver={probe['solver_accuracy']:.3f} ppl={ppl:.2f}",
                flush=True,
            )
            append_jsonl(
                RESULTS_DIR / phase_name / "eval_probe.jsonl",
                {"step": step, "accuracy": probe["accuracy"], "solver_accuracy": probe["solver_accuracy"], "ppl": ppl},
            )
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, accuracy=probe["accuracy"])
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    if checkpoint_path is not None:
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        model.save_checkpoint(checkpoint_path)
                    break
            if early_stop and probe["accuracy"] >= early_stop_threshold:
                full_val = evaluate_proofwriter(model, tokenizer, device, split="validation", desc=f"{phase_name}_fullval")
                append_jsonl(
                    RESULTS_DIR / phase_name / "eval_full_validation.jsonl",
                    {"step": step, "accuracy": full_val["accuracy"], "solver_accuracy": full_val["solver_accuracy"]},
                )
                print(
                    f"  [FULL VAL step {step}] accuracy={full_val['accuracy']:.3f} solver={full_val['solver_accuracy']:.3f}",
                    flush=True,
                )
                if full_val["accuracy"] >= early_stop_threshold:
                    print(f"  Early stop at step {step}: full validation accuracy={full_val['accuracy']:.3f}", flush=True)
                    if checkpoint_path is not None:
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        model.save_checkpoint(checkpoint_path)
                    break
            plot_training_summary(RESULTS_DIR)


def verify_engine(max_records: int = 500) -> float:
    engine = BCPEngine()
    records = load_proofwriter_records("validation", max_records=max_records)
    correct = 0
    total = 0
    for record in records:
        try:
            pw = parse_proofwriter_record(record)
            rp = pw_to_reasoning(pw)
            if engine.solve(rp) == record["answer"]:
                correct += 1
            total += 1
        except ValueError:
            pass
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GPT-2 + BCPEngine on ProofWriter/FOLIO + WikiText.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_bcp.yaml")
    parser.add_argument("--phase1-steps", type=int, default=None)
    parser.add_argument("--phase2-steps", type=int, default=None)
    parser.add_argument("--phase1-batch-size", type=int, default=None)
    parser.add_argument("--phase2-batch-size", type=int, default=None)
    parser.add_argument("--phase3-steps", type=int, default=None)
    parser.add_argument("--phase3-batch-size", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--val-probe-records", type=int, default=None)
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-val-records", type=int, default=None)
    parser.add_argument("--max-test-records", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    raw_args = parser.parse_args()

    cfg = load_config(raw_args.config, {
        "seed": raw_args.seed,
        "phase1.total_steps": raw_args.phase1_steps,
        "phase2.total_steps": raw_args.phase2_steps,
        "phase1.batch_size": raw_args.phase1_batch_size,
        "phase2.batch_size": raw_args.phase2_batch_size,
        "phase1.warmup_steps": raw_args.warmup_steps,
        "phase1.eval_every": raw_args.eval_every,
        "phase2.warmup_steps": raw_args.warmup_steps,
        "phase2.eval_every": raw_args.eval_every,
        "phase3.total_steps": raw_args.phase3_steps,
        "phase3.batch_size": raw_args.phase3_batch_size,
        "phase3.warmup_steps": raw_args.warmup_steps,
        "phase3.eval_every": raw_args.eval_every,
        "data.val_probe_records": raw_args.val_probe_records,
    })
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    data_cfg = cfg.get("data", {})

    args = SimpleNamespace(
        seed=cfg.get("seed", 2026),
        phase1_steps=p1.get("total_steps", 5_000),
        phase2_steps=p2.get("total_steps", 15_000),
        phase1_batch_size=p1.get("batch_size", 32),
        phase2_batch_size=p2.get("batch_size", 32),
        val_probe_records=data_cfg.get("val_probe_records", 5_000),
        phase3_steps=p3.get("total_steps", 15_000),
        phase3_batch_size=p3.get("batch_size", 32),
        max_train_records=raw_args.max_train_records,
        max_val_records=raw_args.max_val_records,
        max_test_records=raw_args.max_test_records,
    )

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    RESULTS_DIR = timestamped_results_dir("gpt2_bcp")
    setup_log_tee(RESULTS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Verifying BCPEngine ===")
    engine_acc = verify_engine(500)
    print(f"  Engine accuracy on 500 validation records: {engine_acc:.3f}")

    print("\n=== Loading language data ===")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    phase1_ckpt = MODELS_DIR / "phase1_final.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline GPT-2 on ProofWriter/FOLIO + WikiText ===")
        baseline = BaselineGPT2LM()
        gen1 = MixedBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            target_fraction=0.20,
            seed=args.seed + 11,
            max_train_records=args.max_train_records,
        )
        train_phase(
            model=baseline,
            generator=gen1,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=args.phase1_steps,
            batch_size=args.phase1_batch_size,
            lm_lr=5e-5,
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 500),
            eval_every=p1.get("eval_every", 500),
            phase_name="phase1",
            hybrid=False,
            val_probe_records=args.val_probe_records,
            patience_steps=p1.get("patience_steps"),
            checkpoint_path=phase1_ckpt,
            log_every=cfg.get("log_every", 100),
        )
        baseline.save_checkpoint(phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    print("\n=== Phase 2: Hybrid GPT-2 + BCPEngine ===")
    hybrid = BCPHybridGPT2(layer_index=LAYER_INDEX)
    hybrid.load_baseline_checkpoint(phase1_ckpt)
    hybrid.to(device)

    ppl_before = evaluate_perplexity(hybrid, lang_val[:64], device)
    print(f"  Perplexity before fine-tuning: {ppl_before:.2f}")

    no_ft_val = evaluate_proofwriter(
        hybrid, tokenizer, device, split="validation",
        max_records=min(args.max_val_records, 1000) if args.max_val_records else 1000,
        desc="no_ft_val",
    )
    print(f"  No-FT validation accuracy={no_ft_val['accuracy']:.3f} solver={no_ft_val['solver_accuracy']:.3f}")

    gen2 = MixedBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        target_fraction=0.50,
        seed=args.seed + 22,
        max_train_records=args.max_train_records,
    )
    train_phase(
        model=hybrid,
        generator=gen2,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=args.phase2_steps,
        batch_size=args.phase2_batch_size,
        lm_lr=1e-5,
        interface_lr=1e-3,
        warmup_steps=p2.get("warmup_steps", 100),
        eval_every=p2.get("eval_every", 100),
        phase_name="phase2",
        hybrid=True,
        val_probe_records=args.val_probe_records,
        phase_number=2,
        early_stop=True,
        early_stop_threshold=1.0,
        patience_steps=p2.get("patience_steps"),
        checkpoint_path=MODELS_DIR / "phase2_final.pt",
        log_every=cfg.get("log_every", 100),
    )

    phase2_ckpt = MODELS_DIR / "phase2_final.pt"
    hybrid.save_checkpoint(phase2_ckpt)

    print("\n=== Phase 3: Self-supervised (no oracle) ===")
    gen3 = MixedBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        target_fraction=0.50,
        seed=args.seed + 33,
        max_train_records=args.max_train_records,
    )
    train_phase(
        model=hybrid,
        generator=gen3,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=args.phase3_steps,
        batch_size=args.phase3_batch_size,
        lm_lr=1e-5,
        interface_lr=1e-3,
        warmup_steps=p3.get("warmup_steps", 100),
        eval_every=p3.get("eval_every", 100),
        phase_name="phase3",
        hybrid=True,
        val_probe_records=args.val_probe_records,
        phase_number=3,
        early_stop=True,
        early_stop_threshold=1.0,
        checkpoint_path=MODELS_DIR / "phase3_final.pt",
        log_every=cfg.get("log_every", 100),
    )

    phase3_ckpt = MODELS_DIR / "phase3_final.pt"
    hybrid.save_checkpoint(phase3_ckpt)

    print("\n=== Final Evaluation ===")
    val_result = evaluate_proofwriter(
        hybrid, tokenizer, device, split="validation",
        max_records=args.max_val_records, desc="final_val",
    )
    test_result = evaluate_proofwriter(
        hybrid, tokenizer, device, split="test",
        max_records=args.max_test_records, desc="final_test",
    )
    folio_result = evaluate_folio(hybrid, tokenizer, device)
    ppl_after = evaluate_perplexity(hybrid, lang_val, device)

    print(f"  ProofWriter val accuracy: {val_result['accuracy']:.3f} (solver: {val_result['solver_accuracy']:.3f})")
    print(f"  ProofWriter test accuracy: {test_result['accuracy']:.3f} (solver: {test_result['solver_accuracy']:.3f})")
    print(f"  FOLIO val accuracy: {folio_result['accuracy']:.3f} (solver: {folio_result['solver_accuracy']:.3f}, parsed: {folio_result['parsed']}/{folio_result['total_records']})")
    print(f"  Final perplexity: {ppl_after:.2f}")
    print(f"\n  By label (ProofWriter validation):")
    for label, stats in val_result["by_label"].items():
        print(f"    {label}: {stats['accuracy']:.3f} ({stats['count']} samples)")
    print(f"\n  By depth (ProofWriter validation):")
    for depth, stats in val_result["by_depth"].items():
        print(f"    depth {depth}: {stats['accuracy']:.3f} ({stats['count']} samples)")

    summary = {
        "engine_accuracy": engine_acc,
        "proofwriter_validation": val_result,
        "proofwriter_test": test_result,
        "folio_validation": folio_result,
        "perplexity_before": ppl_before,
        "perplexity_after": ppl_after,
        "phase3_checkpoint": str(phase3_ckpt),
    }
    results_path = RESULTS_DIR / "final_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()
