import random
from typing import Any

import numpy as np
import torch
from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS
from transformers import PreTrainedTokenizerBase

from embedded_programs.constants import SEQ_LEN, TRAIN_TEMPLATES
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.language import LanguageBatchSource


def arithmetic_sampling_probability(target_fraction: float, avg_arith_tokens: int, seq_len: int) -> float:
    numerator = target_fraction * seq_len
    denominator = avg_arith_tokens + target_fraction * (seq_len - avg_arith_tokens)
    return max(0.0, min(1.0, numerator / denominator))


def build_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    labels = chunk.clone()
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": labels.tolist(),
        "program_mask": [0] * SEQ_LEN,
        "operand_a_positions": [-1] * 10,
        "operand_b_positions": [-1] * 10,
        "operand_a_abacus": [0] * 10,
        "operand_b_abacus": [0] * 10,
        "result_positions": [-1] * OUTPUT_DIGITS,
        "result_token_ids": [-1] * OUTPUT_DIGITS,
        "prediction_positions": [-1] * OUTPUT_DIGITS,
        "num_result_tokens": 0,
        "result_digits": [-1] * OUTPUT_DIGITS,
        "result_abacus": [0] * OUTPUT_DIGITS,
        "a": -1,
        "b": -1,
        "result": -1,
        "width": 10,
        "template": "language",
        "carry_bucket": "language",
    }


class MixedBatchGenerator:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
        templates: tuple | None = None,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = AdditionEncoder(tokenizer)
        self.templates = templates or TRAIN_TEMPLATES
        probe = [
            int(sum(self.encoder.build_sample(random.Random(seed + i), self.templates)["attention_mask"]))
            for i in range(64)
        ]
        avg_arith_tokens = int(np.mean(probe))
        self.arithmetic_probability = arithmetic_sampling_probability(
            target_fraction,
            avg_arith_tokens=avg_arith_tokens,
            seq_len=SEQ_LEN,
        )

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.arithmetic_probability:
                examples.append(self.encoder.build_sample(self.rng, self.templates, training=True))
            else:
                examples.append(build_language_example(self.language_source.next_chunk()))
        return collate_examples(examples)


def collate_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([example[key] for example in examples], dtype=torch.long)
    batch["operand_a_positions"] = torch.tensor([example["operand_a_positions"] for example in examples], dtype=torch.long)
    batch["operand_b_positions"] = torch.tensor([example["operand_b_positions"] for example in examples], dtype=torch.long)
    batch["operand_a_abacus"] = torch.tensor([example["operand_a_abacus"] for example in examples], dtype=torch.long)
    batch["operand_b_abacus"] = torch.tensor([example["operand_b_abacus"] for example in examples], dtype=torch.long)
    batch["result_positions"] = torch.tensor([example["result_positions"] for example in examples], dtype=torch.long)
    batch["result_token_ids"] = torch.tensor([example["result_token_ids"] for example in examples], dtype=torch.long)
    batch["prediction_positions"] = torch.tensor([example["prediction_positions"] for example in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([example["num_result_tokens"] for example in examples], dtype=torch.long)
    batch["result_digits"] = torch.tensor([example["result_digits"] for example in examples], dtype=torch.long)
    batch["result_abacus"] = torch.tensor([example["result_abacus"] for example in examples], dtype=torch.long)
    batch["a"] = torch.tensor([example["a"] for example in examples], dtype=torch.long)
    batch["b"] = torch.tensor([example["b"] for example in examples], dtype=torch.long)
    batch["result"] = torch.tensor([example["result"] for example in examples], dtype=torch.long)
    batch["width"] = torch.tensor([example["width"] for example in examples], dtype=torch.long)
    return batch


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_non_arithmetic_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    batch_size, seq_len = input_ids.shape
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "operand_a_positions": torch.full((batch_size, 10), -1, dtype=torch.long),
        "operand_b_positions": torch.full((batch_size, 10), -1, dtype=torch.long),
        "operand_a_abacus": torch.zeros((batch_size, 10), dtype=torch.long),
        "operand_b_abacus": torch.zeros((batch_size, 10), dtype=torch.long),
        "result_positions": torch.full((batch_size, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_token_ids": torch.full((batch_size, OUTPUT_DIGITS), -1, dtype=torch.long),
        "prediction_positions": torch.full((batch_size, OUTPUT_DIGITS), -1, dtype=torch.long),
        "num_result_tokens": torch.zeros(batch_size, dtype=torch.long),
        "result_digits": torch.full((batch_size, OUTPUT_DIGITS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((batch_size, OUTPUT_DIGITS), dtype=torch.long),
        "a": torch.full((batch_size,), -1, dtype=torch.long),
        "b": torch.full((batch_size,), -1, dtype=torch.long),
        "result": torch.full((batch_size,), -1, dtype=torch.long),
        "width": torch.full((batch_size,), max(seq_len, 10), dtype=torch.long),
    }


def build_generation_batch(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(sequence) for sequence in sequences)
    input_rows: list[list[int]] = []
    attention_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    program_mask_rows: list[list[int]] = []
    for example, sequence in zip(examples, sequences):
        current_len = len(sequence)
        pad = max_len - current_len
        input_rows.append(sequence + [tokenizer.pad_token_id] * pad)
        attention_rows.append([1] * current_len + [0] * pad)
        label_rows.append([-100] * max_len)
        mask = [0] * max_len
        for pos in example["prediction_positions"]:
            if isinstance(pos, int):
                p = pos
            else:
                p = int(pos)
            if 0 <= p < current_len:
                mask[p] = 1
        program_mask_rows.append(mask)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(program_mask_rows, dtype=torch.long),
        "operand_a_positions": torch.tensor([example["operand_a_positions"] for example in examples], dtype=torch.long),
        "operand_b_positions": torch.tensor([example["operand_b_positions"] for example in examples], dtype=torch.long),
        "operand_a_abacus": torch.tensor([example["operand_a_abacus"] for example in examples], dtype=torch.long),
        "operand_b_abacus": torch.tensor([example["operand_b_abacus"] for example in examples], dtype=torch.long),
        "result_positions": torch.tensor([example["result_positions"] for example in examples], dtype=torch.long),
        "result_token_ids": torch.tensor([example["result_token_ids"] for example in examples], dtype=torch.long),
        "prediction_positions": torch.tensor([example["prediction_positions"] for example in examples], dtype=torch.long),
        "num_result_tokens": torch.tensor([example["num_result_tokens"] for example in examples], dtype=torch.long),
        "result_digits": torch.tensor([example["result_digits"] for example in examples], dtype=torch.long),
        "result_abacus": torch.tensor([example["result_abacus"] for example in examples], dtype=torch.long),
        "a": torch.tensor([example["a"] for example in examples], dtype=torch.long),
        "b": torch.tensor([example["b"] for example in examples], dtype=torch.long),
        "result": torch.tensor([example["result"] for example in examples], dtype=torch.long),
        "width": torch.tensor([example["width"] for example in examples], dtype=torch.long),
    }
