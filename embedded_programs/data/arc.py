from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import GPT2TokenizerFast

from embedded_programs.constants import SEQ_LEN
from embedded_programs.data.language import LanguageBatchSource

ARC_DATA_ROOT = Path("/home/data/datasets/arc-agi-2/data")
ARC_TRAINING_DIR = ARC_DATA_ROOT / "training"
ARC_EVALUATION_DIR = ARC_DATA_ROOT / "evaluation"

MAX_GRID_DIM = 30
NUM_COLORS = 10
ARC_SEQ_LEN = 1024

ARC_SPECIAL_TOKENS = [f"<C{i}>" for i in range(NUM_COLORS)] + ["<ROW>", "<GSEP>"]

Grid = list[list[int]]


@dataclass
class ARCTask:
    task_id: str
    train: list[tuple[Grid, Grid]]
    test: list[tuple[Grid, Grid | None]]


def load_arc_task(path: Path) -> ARCTask:
    with open(path) as f:
        data = json.load(f)
    train = [(pair["input"], pair["output"]) for pair in data["train"]]
    test = []
    for pair in data["test"]:
        output = pair.get("output")
        test.append((pair["input"], output))
    return ARCTask(task_id=path.stem, train=train, test=test)


def load_arc_tasks(directory: Path) -> list[ARCTask]:
    tasks = []
    for path in sorted(directory.glob("*.json")):
        tasks.append(load_arc_task(path))
    return tasks


def grid_dimensions(grid: Grid) -> tuple[int, int]:
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    return h, w


def add_arc_special_tokens(tokenizer: GPT2TokenizerFast) -> dict[str, int]:
    existing = set(tokenizer.get_vocab().keys())
    new_tokens = [t for t in ARC_SPECIAL_TOKENS if t not in existing]
    if new_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
    token_map = {}
    for t in ARC_SPECIAL_TOKENS:
        token_map[t] = tokenizer.convert_tokens_to_ids(t)
    return token_map


def grid_to_tokens(grid: Grid, token_map: dict[str, int]) -> list[int]:
    tokens = []
    for r, row in enumerate(grid):
        if r > 0:
            tokens.append(token_map["<ROW>"])
        for cell in row:
            tokens.append(token_map[f"<C{cell}>"])
    return tokens


def tokens_to_grid(tokens: list[int], token_map: dict[str, int]) -> Grid:
    inv_map = {}
    for i in range(NUM_COLORS):
        inv_map[token_map[f"<C{i}>"]] = i
    row_sep = token_map["<ROW>"]

    grid: Grid = [[]]
    for t in tokens:
        if t == row_sep:
            grid.append([])
        elif t in inv_map:
            grid[-1].append(inv_map[t])
    return [row for row in grid if row]


def grid_pair_to_tokens(
    input_grid: Grid,
    output_grid: Grid,
    token_map: dict[str, int],
) -> list[int]:
    in_tokens = grid_to_tokens(input_grid, token_map)
    out_tokens = grid_to_tokens(output_grid, token_map)
    return in_tokens + [token_map["<GSEP>"]] + out_tokens


def task_to_sequence(
    task: ARCTask,
    token_map: dict[str, int],
    include_test_output: bool = True,
) -> tuple[list[int], dict[str, Any]]:
    all_tokens: list[int] = []
    example_boundaries: list[tuple[int, int]] = []
    gsep_positions: list[int] = []
    grid_cell_info: list[dict[str, Any]] = []

    for inp, out in task.train:
        start = len(all_tokens)
        pair_tokens = grid_pair_to_tokens(inp, out, token_map)
        all_tokens.extend(pair_tokens)
        end = len(all_tokens)
        example_boundaries.append((start, end))
        for i, t in enumerate(pair_tokens):
            if t == token_map["<GSEP>"]:
                gsep_positions.append(start + i)
        if len(all_tokens) < ARC_SEQ_LEN:
            all_tokens.append(token_map["<GSEP>"])
            gsep_positions.append(len(all_tokens) - 1)

    test_input_start = len(all_tokens)
    test_inp, test_out = task.test[0]
    test_in_tokens = grid_to_tokens(test_inp, token_map)
    all_tokens.extend(test_in_tokens)
    all_tokens.append(token_map["<GSEP>"])
    gsep_positions.append(len(all_tokens) - 1)

    answer_start = len(all_tokens)
    if include_test_output and test_out is not None:
        test_out_tokens = grid_to_tokens(test_out, token_map)
        all_tokens.extend(test_out_tokens)

    answer_end = len(all_tokens)

    meta = {
        "example_boundaries": example_boundaries,
        "gsep_positions": gsep_positions,
        "test_input_start": test_input_start,
        "answer_start": answer_start,
        "answer_end": answer_end,
        "test_input_grid": test_inp,
        "test_output_grid": test_out,
        "train_pairs": task.train,
    }
    return all_tokens, meta


def build_arc_example(
    task: ARCTask,
    token_map: dict[str, int],
    seq_len: int = ARC_SEQ_LEN,
) -> dict[str, Any] | None:
    tokens, meta = task_to_sequence(task, token_map, include_test_output=True)
    if len(tokens) > seq_len:
        return None

    pad_len = seq_len - len(tokens)
    input_ids = tokens + [0] * pad_len
    attention_mask = [1] * len(tokens) + [0] * pad_len
    labels = [-100] * meta["answer_start"] + tokens[meta["answer_start"]:] + [-100] * pad_len

    answer_positions = list(range(meta["answer_start"], meta["answer_end"]))
    program_mask = [0] * seq_len
    for p in answer_positions:
        if p < seq_len:
            program_mask[p] = 1

    grid_positions: list[int] = []
    grid_coords: list[tuple[int, int]] = []
    color_token_ids = {token_map[f"<C{i}>"] for i in range(NUM_COLORS)}
    r, c = 0, 0
    for i, t in enumerate(tokens):
        if t in color_token_ids:
            grid_positions.append(i)
            grid_coords.append((r, c))
            c += 1
        elif t == token_map["<ROW>"]:
            r += 1
            c = 0
        elif t == token_map["<GSEP>"]:
            r, c = 0, 0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "is_arc": 1,
        "task_id": task.task_id,
        "answer_positions": answer_positions,
        "gsep_positions": meta["gsep_positions"],
        "example_boundaries": meta["example_boundaries"],
        "test_input_start": meta["test_input_start"],
        "answer_start": meta["answer_start"],
        "answer_end": meta["answer_end"],
        "grid_positions": grid_positions,
        "grid_coords": grid_coords,
        "test_input_grid": meta["test_input_grid"],
        "test_output_grid": meta["test_output_grid"],
        "train_pairs": meta["train_pairs"],
    }


def collate_arc_batch(examples: list[dict[str, Any]]) -> dict[str, Any]:
    batch: dict[str, Any] = {}
    max_len = max(len(ex["input_ids"]) for ex in examples)
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        rows = []
        for ex in examples:
            row = ex[key]
            pad_val = -100 if key == "labels" else 0
            rows.append(row + [pad_val] * (max_len - len(row)))
        batch[key] = torch.tensor(rows, dtype=torch.long)
    batch["is_arc"] = torch.tensor([ex["is_arc"] for ex in examples], dtype=torch.bool)

    batch["_meta"] = [
        {
            "task_id": ex["task_id"],
            "answer_positions": ex["answer_positions"],
            "gsep_positions": ex["gsep_positions"],
            "example_boundaries": ex["example_boundaries"],
            "test_input_start": ex["test_input_start"],
            "answer_start": ex["answer_start"],
            "answer_end": ex["answer_end"],
            "grid_positions": ex["grid_positions"],
            "grid_coords": ex["grid_coords"],
            "test_input_grid": ex["test_input_grid"],
            "test_output_grid": ex["test_output_grid"],
            "train_pairs": ex["train_pairs"],
        }
        for ex in examples
    ]
    return batch


def build_arc_language_example(
    chunk: torch.Tensor,
    seq_len: int = ARC_SEQ_LEN,
) -> dict[str, Any]:
    ids = chunk.tolist()
    pad_len = seq_len - len(ids)
    if pad_len > 0:
        ids = ids + [0] * pad_len
    elif pad_len < 0:
        ids = ids[:seq_len]
    return {
        "input_ids": ids,
        "attention_mask": [1] * min(len(chunk), seq_len) + [0] * max(pad_len, 0),
        "labels": ids[:],
        "program_mask": [0] * seq_len,
        "is_arc": 0,
        "task_id": "language",
        "answer_positions": [],
        "gsep_positions": [],
        "example_boundaries": [],
        "test_input_start": -1,
        "answer_start": -1,
        "answer_end": -1,
        "grid_positions": [],
        "grid_coords": [],
        "test_input_grid": None,
        "test_output_grid": None,
        "train_pairs": [],
    }


class ARCBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        token_map: dict[str, int],
        arc_tasks: list[ARCTask],
        language_chunks: torch.Tensor,
        arc_fraction: float = 0.5,
        seed: int = 2026,
        seq_len: int = ARC_SEQ_LEN,
    ):
        self.token_map = token_map
        self.arc_tasks = arc_tasks
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.arc_fraction = arc_fraction
        self.rng = random.Random(seed)
        self.seq_len = seq_len
        self._prebuilt: list[dict[str, Any]] = []
        for task in arc_tasks:
            ex = build_arc_example(task, token_map, seq_len)
            if ex is not None:
                self._prebuilt.append(ex)

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.arc_fraction and self._prebuilt:
                examples.append(self.rng.choice(self._prebuilt))
            else:
                chunk = self.language_source.next_chunk()
                examples.append(build_arc_language_example(chunk, self.seq_len))
        return collate_arc_batch(examples)


def move_arc_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out
