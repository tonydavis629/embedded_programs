"""
Curriculum-aware batch generator for Horn clause training.

Supports phased data mixing: synthetic-only early training with gradual
introduction of real ProofWriter data. Works with any HuggingFace tokenizer.

Shared utilities (collation, evaluation, oracle target building) are
factored here so both GPT-2 and Qwen training scripts can import them.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine,
    PREDICATES,
    PRED_INDEX,
    N_PRED,
    N_UNARY,
    _is_universal_unary,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
)
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
    LABEL_TO_INDEX as HC_LABEL_TO_INDEX,
)
from embedded_programs.data.proofwriter import (
    PROOFWRITER_ROOT,
    PWProblem,
    parse_proofwriter_record,
)
from embedded_programs.data.nli import (
    NLIDataEncoder,
    build_nli_language_example,
    collate_nli_examples,
    move_nli_batch,
)
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.data.synthetic_horn_clause import (
    SyntheticHornClauseSource,
    _atom_to_text,
    _rule_to_text,
)

SEQ_LEN = 256
LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}

# ProofWriter dataset uses "True"/"False"/"Unknown" — map to natural language
_ANSWER_TEXT = {"True": "Yes", "False": "No", "Unknown": "Unknown"}


# ---------------------------------------------------------------------------
# JSONL random access (copied from train_gpt2_horn_clause.py to avoid import)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Natural language tokenizer for ProofWriter records
# ---------------------------------------------------------------------------

# Templates: (intro, question_format, answer_format)
_NL_ENCODE_TEMPLATES: list[tuple[str, str, str]] = [
    ("{context}", " {question}", " {answer}"),
    ("{context}", " Is it the case that {question_lower}", " {answer}"),
    ("Consider the following. {context}", " {question}", " {answer}"),
    ("Given that {context_lower}", " {question}", " {answer}"),
    ("{context}", " Based on the above, {question_lower}", " {answer}"),
]


def encode_pw_natural_language(
    record: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    rng: random.Random,
    max_seq_len: int = SEQ_LEN,
) -> dict[str, Any]:
    """Tokenize a ProofWriter record into natural language format.

    Replaces NLIDataEncoder.build_sample() for this pipeline — no
    ``Context:`` / ``Question:`` / ``Answer:`` delimiters.
    """
    context = record["context"].strip()
    question = record["question"].strip().rstrip(".")
    answer = _ANSWER_TEXT.get(record["answer"], record["answer"])

    template = rng.choice(_NL_ENCODE_TEMPLATES)
    intro_tmpl, q_tmpl, a_tmpl = template

    intro = intro_tmpl.format(
        context=context,
        context_lower=context[0].lower() + context[1:] if context else "",
    )
    q_text = q_tmpl.format(
        question=question + "?",
        question_lower=question[0].lower() + question[1:] + "?" if question else "?",
    )
    a_text = a_tmpl.format(answer=answer)

    prompt_text = intro + q_text
    full_text = prompt_text + a_text

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    answer_ids = full_ids[len(prompt_ids):]
    eos_id = tokenizer.eos_token_id

    # Truncate prompt if needed
    max_prompt = max_seq_len - len(answer_ids) - 1  # -1 for eos
    truncated_context = False
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[:max_prompt]
        truncated_context = True

    input_ids = prompt_ids + answer_ids + [eos_id]
    seq_len = len(input_ids)

    # Pad to max_seq_len
    pad_len = max_seq_len - seq_len
    attention_mask = [1] * seq_len + [0] * pad_len
    labels = [-100] * len(prompt_ids) + answer_ids + [eos_id] + [-100] * pad_len

    # program_mask: mark the answer region
    program_mask = [0] * len(prompt_ids) + [1] * len(answer_ids) + [0] + [0] * pad_len

    input_ids = input_ids + [tokenizer.pad_token_id or eos_id] * pad_len

    # Prediction position: last token of the prompt (where model predicts the answer)
    pred_pos = len(prompt_ids) - 1

    # Answer token IDs
    answer_token_id = tokenizer.encode(f" {answer}", add_special_tokens=False)

    depth = record.get("depth", -1)
    if depth is None:
        depth = -1

    return {
        "input_ids": input_ids[:max_seq_len],
        "attention_mask": attention_mask[:max_seq_len],
        "labels": labels[:max_seq_len],
        "program_mask": program_mask[:max_seq_len],
        "prediction_positions": [pred_pos],
        "answer_token_ids": answer_token_id[:1] if answer_token_id else [-1],
        "num_answer_tokens": 1,
        "depth": depth,
        "is_nli": True,
        "truncated_context": truncated_context,
        "truncated_question": False,
        "dataset": record.get("dataset", "proofwriter"),
        "task_type": "nli",
        "answer_space": "ternary",
        "record_id": record.get("id", "unknown"),
    }


# ---------------------------------------------------------------------------
# Collation (mirrors train_gpt2_horn_clause.py)
# ---------------------------------------------------------------------------

def collate_pw_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch = collate_nli_examples(examples)
    problems = {}
    oracle_answers = {}
    text_answers = {}
    entity_positions = {}
    oracle_tt_targets = {}
    oracle_fact_targets = {}
    query_targets = {}
    predicate_positions = {}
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
        ent_pos = example.get("_entity_positions")
        if ent_pos is not None:
            entity_positions[index] = ent_pos
        oracle_tt = example.get("_oracle_tt")
        if oracle_tt is not None:
            oracle_tt_targets[index] = (
                torch.from_numpy(example["_oracle_tt"]),
                torch.from_numpy(example["_oracle_tt_mask"]),
            )
        known_target = example.get("_oracle_known_target")
        if known_target is not None:
            oracle_fact_targets[index] = (
                torch.from_numpy(example["_oracle_known_target"]),
                torch.from_numpy(example["_oracle_polarity_target"]),
                torch.from_numpy(example["_oracle_known_mask"]),
                torch.from_numpy(example["_oracle_polarity_mask"]),
            )
        q_ent = example.get("_query_entity_target")
        q_pred = example.get("_query_pred_target")
        if q_ent is not None and q_pred is not None:
            query_targets[index] = (q_ent, q_pred)
        pred_pos = example.get("_predicate_positions")
        if pred_pos is not None:
            predicate_positions[index] = pred_pos
    oracle_rule_targets = {}
    for index, example in enumerate(examples):
        rt_pos = example.get("_oracle_rule_target_pos")
        if rt_pos is not None and example["is_nli"]:
            oracle_rule_targets[index] = (
                torch.from_numpy(example["_oracle_rule_target_pos"]),
                torch.from_numpy(example["_oracle_rule_target_neg"]),
                torch.from_numpy(example["_oracle_cons_target_pos"]),
                torch.from_numpy(example["_oracle_cons_target_neg"]),
                torch.from_numpy(example["_oracle_threshold_target"]),
                torch.from_numpy(example["_oracle_rule_mask"]),
                torch.from_numpy(example["_oracle_cons_mask"]),
                torch.from_numpy(example["_oracle_threshold_mask"]),
            )
    batch["_problems"] = problems
    batch["_oracle_answers"] = oracle_answers
    batch["_text_answers"] = text_answers
    batch["_entity_positions"] = entity_positions
    batch["_oracle_tt_targets"] = oracle_tt_targets
    batch["_oracle_fact_targets"] = oracle_fact_targets
    batch["_query_targets"] = query_targets
    batch["_predicate_positions"] = predicate_positions
    batch["_oracle_rule_targets"] = oracle_rule_targets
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
        "_meta": {
            "dataset": ["language"] * batch_size,
            "task_type": ["language_modeling"] * batch_size,
            "answer_space": ["none"] * batch_size,
            "record_id": ["language"] * batch_size,
        },
        "_problems": {},
    }


def pw_focus_loss(logits: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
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


# ---------------------------------------------------------------------------
# Shared eval + position finding utilities
# ---------------------------------------------------------------------------

def find_positions_in_ids(
    input_ids: list[int],
    seq_len: int,
    name: str,
    tokenizer: PreTrainedTokenizerBase,
    with_space: bool = True,
) -> int:
    """Find last token position for a name in input_ids.

    Tries multiple case variants (original, title, capitalize, lower) to handle
    mismatches between entity casing from _collect_entities() and surface text.
    """
    name_variants = list(dict.fromkeys([
        name, name.title(), name.capitalize(), name.lower(),
    ]))
    candidates = []
    for variant in name_variants:
        if with_space:
            candidates.append(tokenizer.encode(f" {variant}", add_special_tokens=False))
        candidates.append(tokenizer.encode(variant, add_special_tokens=False))
    found = -1
    for tokens in candidates:
        if not tokens:
            continue
        for i in range(seq_len - len(tokens) + 1):
            if input_ids[i:i + len(tokens)] == tokens:
                found = i + len(tokens) - 1
    return found


def build_eval_batch(
    tokenizer: PreTrainedTokenizerBase,
    samples: list[dict[str, Any]],
    problems: list[PWProblem],
) -> dict[str, Any]:
    """Build an evaluation batch from pre-encoded samples + their problems."""
    engine = HornClauseEngine()
    prompt_lengths = [sample["prediction_positions"][0] + 1 for sample in samples]
    max_len = max(prompt_lengths)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    input_rows: list[list[int]] = []
    attention_rows: list[list[int]] = []
    pred_positions: list[list[int]] = []
    entity_positions: dict[int, list[int]] = {}
    predicate_positions: dict[int, list[int]] = {}
    for idx, (sample, prompt_len, problem) in enumerate(zip(samples, prompt_lengths, problems)):
        prefix = sample["input_ids"][:prompt_len]
        pad = max_len - prompt_len
        input_rows.append(prefix + [pad_id] * pad)
        attention_rows.append([1] * prompt_len + [0] * pad)
        pred_positions.append([prompt_len - 1])

        ent_pos = []
        for ent_name in engine._collect_entities(problem):
            ent_pos.append(find_positions_in_ids(prefix, prompt_len, ent_name, tokenizer))
        entity_positions[idx] = ent_pos

        p_pos = []
        for pred_name in PREDICATES:
            p_pos.append(find_positions_in_ids(prefix, prompt_len, pred_name, tokenizer))
        predicate_positions[idx] = p_pos

    batch: dict[str, Any] = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "labels": torch.full((len(samples), max_len), -100, dtype=torch.long),
        "program_mask": torch.zeros((len(samples), max_len), dtype=torch.long),
        "prediction_positions": torch.tensor(pred_positions, dtype=torch.long),
        "answer_token_ids": torch.full((len(samples), 1), -1, dtype=torch.long),
        "num_answer_tokens": torch.ones(len(samples), dtype=torch.long),
        "depth": torch.tensor([sample.get("depth", -1) for sample in samples], dtype=torch.long),
        "is_nli": torch.ones(len(samples), dtype=torch.bool),
        "truncated_context": torch.tensor(
            [sample.get("truncated_context", False) for sample in samples], dtype=torch.bool,
        ),
        "truncated_question": torch.tensor(
            [sample.get("truncated_question", False) for sample in samples], dtype=torch.bool,
        ),
        "_meta": {
            "dataset": [sample.get("dataset", "proofwriter") for sample in samples],
            "task_type": [sample.get("task_type", "nli") for sample in samples],
            "answer_space": [sample.get("answer_space", "ternary") for sample in samples],
            "record_id": [sample.get("record_id", "unknown") for sample in samples],
        },
        "_problems": {idx: problem for idx, problem in enumerate(problems)},
        "_entity_positions": entity_positions,
        "_predicate_positions": predicate_positions,
    }
    return batch


# ---------------------------------------------------------------------------
# Oracle target builder
# ---------------------------------------------------------------------------

def build_oracle_targets(problem: PWProblem, engine: HornClauseEngine) -> dict[str, Any]:
    """Build oracle truth table, query, and rule targets for structural supervision."""
    entities = engine._collect_entities(problem)
    n_ent = len(entities)
    ent_idx = {name: i for i, name in enumerate(entities)}

    oracle_tt = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(oracle_tt, problem.facts, ent_idx)

    target_tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
    target_tt[:n_ent, :N_PRED] = oracle_tt[:, :N_PRED]
    target_tt[:n_ent, MAX_PRED_SLOTS:MAX_PRED_SLOTS + N_PRED] = oracle_tt[:, N_PRED:]

    tt_mask = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
    tt_mask[:n_ent, :N_PRED] = 1.0

    known_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
    polarity_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
    known_mask = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)

    for e in range(n_ent):
        for p in range(N_PRED):
            known_mask[e, p] = 1.0
            pos_stated = oracle_tt[e, p] > 0.5
            neg_stated = oracle_tt[e, N_PRED + p] > 0.5
            if pos_stated or neg_stated:
                known_target[e, p] = 1.0
                polarity_target[e, p] = 1.0 if pos_stated else 0.0

    polarity_mask = known_target.copy()

    q_subject = problem.query.subject
    q_ent_target = ent_idx.get(q_subject, -1)
    q_pred = problem.query.relation
    q_negated = problem.query.negated
    q_pred_target = PRED_INDEX.get(q_pred, -1)
    if q_pred_target >= 0 and q_negated:
        q_pred_target += MAX_PRED_SLOTS

    universal_rules = [r for r in problem.rules if _is_universal_unary(r)]
    W_rule_oracle, W_cons_oracle, thresh_oracle = engine._build_rule_matrices(universal_rules)
    n_rules_actual = len(universal_rules)

    rule_target_pos = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    rule_target_neg = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    cons_target_pos = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
    cons_target_neg = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
    threshold_target = np.ones(MAX_RULES, dtype=np.float32)

    if n_rules_actual > 0:
        rule_target_pos[:N_PRED, :n_rules_actual] = W_rule_oracle[:N_PRED, :]
        rule_target_neg[:N_PRED, :n_rules_actual] = W_rule_oracle[N_PRED:, :]
        cons_target_pos[:n_rules_actual, :N_PRED] = W_cons_oracle[:, :N_PRED]
        cons_target_neg[:n_rules_actual, :N_PRED] = W_cons_oracle[:, N_PRED:]
        threshold_target[:n_rules_actual] = thresh_oracle

    rule_mask = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    rule_mask[:N_PRED, :n_rules_actual] = 1.0
    cons_mask = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
    cons_mask[:n_rules_actual, :N_PRED] = 1.0
    threshold_mask = np.zeros(MAX_RULES, dtype=np.float32)
    threshold_mask[:n_rules_actual] = 1.0

    return {
        "_oracle_tt": target_tt,
        "_oracle_tt_mask": tt_mask,
        "_oracle_known_target": known_target,
        "_oracle_polarity_target": polarity_target,
        "_oracle_known_mask": known_mask,
        "_oracle_polarity_mask": polarity_mask,
        "_query_entity_target": q_ent_target,
        "_query_pred_target": q_pred_target,
        "_oracle_rule_target_pos": rule_target_pos,
        "_oracle_rule_target_neg": rule_target_neg,
        "_oracle_cons_target_pos": cons_target_pos,
        "_oracle_cons_target_neg": cons_target_neg,
        "_oracle_threshold_target": threshold_target,
        "_oracle_rule_mask": rule_mask,
        "_oracle_cons_mask": cons_mask,
        "_oracle_threshold_mask": threshold_mask,
    }


# ---------------------------------------------------------------------------
# Curriculum batch generator
# ---------------------------------------------------------------------------

class CurriculumPWBatchGenerator:
    """Generates mixed batches with controllable synthetic/real data fraction.

    Mutable controls (set per-step by the training loop):
      - synthetic_fraction: 1.0 = all synthetic, 0.0 = all real ProofWriter
      - max_depth: max inference depth for synthetic problems
      - target_fraction: ProofWriter vs language mixing ratio
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        language_chunks: torch.Tensor,
        seed: int,
        max_train_records: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self._engine = HornClauseEngine()

        # Real data source
        self.real_source = JsonlRandomAccess(
            PROOFWRITER_ROOT / "train.jsonl", max_records=max_train_records,
        )

        # Synthetic data source
        self.synthetic_source = SyntheticHornClauseSource(seed=seed)

        # Mutable controls
        self.synthetic_fraction: float = 1.0
        self.target_fraction: float = 0.50

    def set_synthetic_fraction(self, fraction: float) -> None:
        self.synthetic_fraction = max(0.0, min(1.0, fraction))

    def set_max_depth(self, depth: int) -> None:
        self.synthetic_source.set_max_depth(depth)

    def set_target_fraction(self, fraction: float) -> None:
        self.target_fraction = fraction

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.target_fraction:
                sample = self._build_nli_sample()
                if sample is not None:
                    examples.append(sample)
                else:
                    examples.append(build_nli_language_example(self.language_source.next_chunk()))
            else:
                examples.append(build_nli_language_example(self.language_source.next_chunk()))
        return collate_pw_examples(examples)

    def _build_nli_sample(self) -> dict[str, Any] | None:
        """Build a single NLI sample from either synthetic or real data."""
        use_synthetic = self.rng.random() < self.synthetic_fraction

        for _ in range(10):
            try:
                if use_synthetic:
                    record = self.synthetic_source.sample(self.rng)
                    problem = record["_problem"]
                else:
                    record = self.real_source.sample(self.rng)
                    problem = parse_proofwriter_record(record)

                sample = encode_pw_natural_language(record, self.tokenizer, self.rng)
                sample["_problem"] = problem

                oracle_label = self._engine.solve(problem)
                sample["_oracle_answer"] = HC_LABEL_TO_INDEX[oracle_label]

                text_answer = _ANSWER_TEXT.get(record.get("answer", ""), record.get("answer", ""))
                if text_answer in HC_LABEL_TO_INDEX:
                    sample["_text_answer"] = HC_LABEL_TO_INDEX[text_answer]

                # Entity positions
                sample["_entity_positions"] = self._find_entity_positions(sample, problem)

                # Oracle targets
                oracle_targets = build_oracle_targets(problem, self._engine)
                for key, val in oracle_targets.items():
                    sample[key] = val

                # Predicate positions
                sample["_predicate_positions"] = self._find_predicate_positions(sample)

                return sample
            except (ValueError, KeyError):
                continue
        return None

    def _find_predicate_positions(self, sample: dict[str, Any]) -> list[int]:
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        return [
            find_positions_in_ids(input_ids, seq_len, pred_name, self.tokenizer)
            for pred_name in PREDICATES
        ]

    def _find_entity_positions(self, sample: dict[str, Any], problem: PWProblem) -> list[int]:
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        return [
            find_positions_in_ids(input_ids, seq_len, entity, self.tokenizer)
            for entity in self._engine._collect_entities(problem)
        ]
