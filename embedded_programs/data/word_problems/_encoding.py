from __future__ import annotations

import random
from typing import Any, Sequence

import torch
from transformers import GPT2TokenizerFast

from embedded_programs.constants import SEQ_LEN
from embedded_programs.data.language import LanguageBatchSource

from ._common import (
    MAX_ANSWER_TOKENS,
    MAX_ARGUMENTS,
    PROGRAM_FAMILY_TO_ID,
    PROGRAM_TEMPLATE_TO_ID,
    _canonical_text,
)


def _truncate_with_budget(tokens: list[int], budget: int, trunc_marker: list[int]) -> tuple[list[int], bool]:
    if len(tokens) <= budget:
        return list(tokens), False
    if budget <= 0:
        return [], True
    if len(trunc_marker) >= budget:
        return trunc_marker[:budget], True
    keep = budget - len(trunc_marker)
    return tokens[:keep] + trunc_marker, True


class WordProblemDataEncoder:
    def __init__(self, tokenizer: GPT2TokenizerFast, max_seq_len: int = SEQ_LEN, mode: str = "hybrid"):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.mode = mode
        self._trunc_marker = tokenizer.encode(" ... ", add_special_tokens=False)

    def build_sample(self, record: dict[str, Any]) -> dict[str, Any]:
        dataset = str(record["dataset"])
        question = _canonical_text(str(record["question"]))
        answer_text = _canonical_text(str(record["answer_text"]))
        answer_value = float(record["answer_value"])
        prefix_ids = self.tokenizer.encode(f"Dataset: {dataset}\nProblem:\n", add_special_tokens=False)
        question_ids = self.tokenizer.encode(question, add_special_tokens=False)
        answer_prefix_ids = self.tokenizer.encode("\nAnswer:", add_special_tokens=False)
        answer_ids = self.tokenizer.encode(f" {answer_text}", add_special_tokens=False)[:MAX_ANSWER_TOKENS]
        eos_id = self.tokenizer.eos_token_id

        reserved = len(prefix_ids) + len(answer_prefix_ids) + len(answer_ids) + 1
        question_budget = self.max_seq_len - reserved
        question_ids, truncated_question = _truncate_with_budget(question_ids, question_budget, self._trunc_marker)

        full_ids = prefix_ids + question_ids + answer_prefix_ids + answer_ids + [eos_id]
        answer_start = len(prefix_ids) + len(question_ids) + len(answer_prefix_ids)
        answer_end = min(answer_start + len(answer_ids), len(full_ids) - 1)
        prediction_positions = [pos - 1 for pos in range(answer_start, answer_end) if pos > 0]

        attention_mask = [1] * len(full_ids)
        labels = list(full_ids)
        program_mask = [0] * len(full_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(program_mask):
                program_mask[pos] = 1

        pad = self.max_seq_len - len(full_ids)
        input_ids = full_ids + [self.tokenizer.pad_token_id] * pad
        attention = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        arguments = list(record.get("arguments", []))[:MAX_ARGUMENTS]
        argument_values = [float(arg.get("value", 0.0)) for arg in arguments]
        argument_mask = [1] * len(argument_values)
        argument_values = argument_values + [0.0] * (MAX_ARGUMENTS - len(argument_values))
        argument_mask = argument_mask + [0] * (MAX_ARGUMENTS - len(argument_mask))

        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
            "program_mask": program_mask,
            "prediction_positions": prediction_positions,
            "answer_token_ids": full_ids[answer_start:answer_end],
            "num_answer_tokens": max(answer_end - answer_start, 0),
            "dataset": dataset,
            "domain": record["domain"],
            "record_id": record["id"],
            "program_family": record["program_family"],
            "program_template": record["program_template"],
            "program_family_id": PROGRAM_FAMILY_TO_ID.get(record["program_family"], 0),
            "program_template_id": PROGRAM_TEMPLATE_TO_ID.get(record["program_template"], 0),
            "argument_values": argument_values,
            "argument_mask": argument_mask,
            "answer_value": answer_value,
            "is_word_problem": 1,
            "truncated_question": int(truncated_question),
        }


def build_word_problem_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * len(chunk),
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * len(chunk),
        "prediction_positions": [],
        "answer_token_ids": [],
        "num_answer_tokens": 0,
        "dataset": "language",
        "domain": "language",
        "record_id": "language",
        "program_family": "none",
        "program_template": "none",
        "program_family_id": 0,
        "program_template_id": 0,
        "argument_values": [0.0] * MAX_ARGUMENTS,
        "argument_mask": [0] * MAX_ARGUMENTS,
        "answer_value": 0.0,
        "is_word_problem": 0,
        "truncated_question": 0,
    }


def collate_word_problem_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch: dict[str, Any] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([example[key] for example in examples], dtype=torch.long)

    max_pred = max((len(example["prediction_positions"]) for example in examples), default=0)
    max_answer = max((len(example["answer_token_ids"]) for example in examples), default=0)
    pred_rows = []
    answer_rows = []
    for example in examples:
        pred_rows.append(example["prediction_positions"] + [-1] * (max_pred - len(example["prediction_positions"])))
        answer_rows.append(example["answer_token_ids"] + [-1] * (max_answer - len(example["answer_token_ids"])))
    batch["prediction_positions"] = torch.tensor(pred_rows, dtype=torch.long) if pred_rows else torch.empty((len(examples), 0), dtype=torch.long)
    batch["answer_token_ids"] = torch.tensor(answer_rows, dtype=torch.long) if answer_rows else torch.empty((len(examples), 0), dtype=torch.long)
    batch["num_answer_tokens"] = torch.tensor([example["num_answer_tokens"] for example in examples], dtype=torch.long)
    batch["program_family_id"] = torch.tensor([example["program_family_id"] for example in examples], dtype=torch.long)
    batch["program_template_id"] = torch.tensor([example["program_template_id"] for example in examples], dtype=torch.long)
    batch["argument_values"] = torch.tensor([example["argument_values"] for example in examples], dtype=torch.float32)
    batch["argument_mask"] = torch.tensor([example["argument_mask"] for example in examples], dtype=torch.bool)
    batch["answer_value"] = torch.tensor([example["answer_value"] for example in examples], dtype=torch.float32)
    batch["is_word_problem"] = torch.tensor([example["is_word_problem"] for example in examples], dtype=torch.bool)
    batch["truncated_question"] = torch.tensor([example["truncated_question"] for example in examples], dtype=torch.bool)
    batch["_meta"] = {
        "dataset": [example["dataset"] for example in examples],
        "domain": [example["domain"] for example in examples],
        "record_id": [example["record_id"] for example in examples],
        "program_family": [example["program_family"] for example in examples],
        "program_template": [example["program_template"] for example in examples],
    }
    return batch


def move_word_problem_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


class WordProblemBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        records: Sequence[dict[str, Any]],
        seed: int,
        language_chunks: torch.Tensor | None = None,
        target_fraction: float = 1.0,
    ):
        if not records and language_chunks is None:
            raise ValueError("WordProblemBatchGenerator needs records or language chunks")
        self.records = list(records)
        self.rng = random.Random(seed)
        self.encoder = WordProblemDataEncoder(tokenizer)
        self.language_source = LanguageBatchSource(language_chunks, seed) if language_chunks is not None else None
        self.target_fraction = target_fraction if self.language_source is not None else 1.0

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            use_task_example = self.language_source is None or self.rng.random() < self.target_fraction
            if use_task_example:
                record = self.records[self.rng.randrange(len(self.records))]
                examples.append(self.encoder.build_sample(record))
            else:
                examples.append(build_word_problem_language_example(self.language_source.next_chunk()))
        return collate_word_problem_examples(examples)
