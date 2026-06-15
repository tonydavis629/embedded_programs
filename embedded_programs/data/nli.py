from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import quote

import pyarrow.parquet as pq
import requests
import torch
from huggingface_hub import snapshot_download
from transformers import GPT2TokenizerFast

from embedded_programs.constants import HF_HOME, SEQ_LEN
from embedded_programs.data.language import LanguageBatchSource

NLI_DATA_ROOT = Path("/home/data/datasets/nli")
NLI_RAW_ROOT = NLI_DATA_ROOT / "phase0_raw"
NLI_NORMALIZED_ROOT = NLI_DATA_ROOT / "phase1_normalized"
NLI_SUMMARY_PATH = NLI_NORMALIZED_ROOT / "summary.md"
NLI_COUNTS_PATH = NLI_NORMALIZED_ROOT / "counts.json"

PROOFWRITER_DATASET = "tasksource/proofwriter"
FOLIO_DATASET = "tasksource/folio"
CLUTRR_DATASET = "CLUTRR/v1"
PRONTOQA_DATASET = "tasksource/prontoqa"

MAX_ANSWER_TOKENS = 16
PARQUET_BATCH_SIZE = 4096
HTTP_TIMEOUT = 120


def _ensure_nli_dirs() -> None:
    for path in (HF_HOME, NLI_RAW_ROOT, NLI_NORMALIZED_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def _json_dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=True, sort_keys=False)


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_json_dumps(record) + "\n")
            count += 1
    return count


def _append_jsonl(handle, record: dict[str, Any]) -> None:
    handle.write(_json_dumps(record) + "\n")


def _stable_split(key: str) -> str:
    bucket = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return "train"
    if bucket == 8:
        return "validation"
    return "test"


def _normalize_label(label: str) -> str:
    mapping = {
        "true": "Yes",
        "false": "No",
        "unknown": "Unknown",
        "uncertain": "Unknown",
    }
    return mapping.get(label.strip().lower(), label.strip())


def _canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ").strip())


def _fetch_parquet_manifest(dataset_name: str) -> list[dict[str, Any]]:
    encoded = quote(dataset_name, safe="")
    url = f"https://datasets-server.huggingface.co/parquet?dataset={encoded}"
    response = requests.get(url, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    failures = payload.get("failed") or []
    if failures:
        raise RuntimeError(f"Parquet manifest failed for {dataset_name}: {failures}")
    return payload.get("parquet_files", [])


def _download_file(url: str, destination: Path, force: bool = False) -> Path:
    if destination.exists() and not force:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=HTTP_TIMEOUT) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    return destination


def _iter_parquet_rows(path: Path) -> Iterable[dict[str, Any]]:
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=PARQUET_BATCH_SIZE):
        for row in batch.to_pylist():
            yield row


def _download_parquet_dataset(dataset_name: str, local_name: str, force: bool = False) -> list[Path]:
    downloaded: list[Path] = []
    for item in _fetch_parquet_manifest(dataset_name):
        destination = NLI_RAW_ROOT / local_name / item["config"] / item["split"] / item["filename"]
        downloaded.append(_download_file(item["url"], destination, force=force))
    return downloaded


def _copy_snapshot_to_raw(repo_id: str, local_name: str, force: bool = False) -> Path:
    local_dir = NLI_RAW_ROOT / local_name / "repo"
    if local_dir.exists() and force:
        shutil.rmtree(local_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    return local_dir


def _proofwriter_record(row: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "dataset": "proofwriter",
        "split": split,
        "task_type": "nli",
        "answer_space": "ternary",
        "context": _canonical_text(str(row["theory"])),
        "question": _canonical_text(str(row["question"])),
        "answer": _normalize_label(str(row["answer"])),
        "depth": int(row["QDep"]) if row.get("QDep") is not None else None,
        "metadata": {
            "config": row.get("config"),
            "max_depth": row.get("maxD"),
            "n_fact": row.get("NFact"),
            "n_rule": row.get("NRule"),
            "question_length": row.get("QLen"),
            "all_proofs": row.get("allProofs"),
        },
    }


def _folio_record(row: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "id": f"folio-{row['story_id']}-{row['example_id']}",
        "dataset": "folio",
        "split": split,
        "task_type": "nli",
        "answer_space": "ternary",
        "context": _canonical_text(str(row["premises"])),
        "question": _canonical_text(str(row["conclusion"])),
        "answer": _normalize_label(str(row["label"])),
        "depth": None,
        "metadata": {
            "story_id": row.get("story_id"),
            "example_id": row.get("example_id"),
            "premises_fol": row.get("premises-FOL"),
            "conclusion_fol": row.get("conclusion-FOL"),
            "source_label": row.get("label"),
        },
    }


def _clutrr_query_pair(query: str) -> tuple[str, str]:
    first, second = ast.literal_eval(query)
    return str(first), str(second)


def _clutrr_depth(row: dict[str, Any]) -> int | None:
    try:
        edge_types = ast.literal_eval(str(row["edge_types"]))
        return len(edge_types)
    except (SyntaxError, ValueError):
        return None


def _clutrr_record(row: dict[str, Any], split: str, config: str) -> dict[str, Any]:
    source, target = _clutrr_query_pair(str(row["query"]))
    return {
        "id": f"clutrr-{config}-{row['id']}",
        "dataset": "clutrr",
        "split": split,
        "task_type": "relation_classification",
        "answer_space": "relation",
        "context": _canonical_text(str(row.get("clean_story") or row["story"])),
        "question": f"What is the relation between {source} and {target}?",
        "answer": _canonical_text(str(row["target_text"])),
        "depth": _clutrr_depth(row),
        "metadata": {
            "config": config,
            "target_index": row.get("target"),
            "query_pair": [source, target],
            "task_name": row.get("task_name"),
            "proof_state": row.get("proof_state"),
            "edge_types": row.get("edge_types"),
            "story_edges": row.get("story_edges"),
            "task_split": row.get("task_split"),
        },
    }


def _prontoqa_hypothesis(query: str) -> str:
    text = _canonical_text(query)
    if text.lower().startswith("prove:"):
        text = text.split(":", 1)[1].strip()
    return text


def _prontoqa_record(
    filename: str,
    example_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    test_example = payload["test_example"]
    split = _stable_split(f"{filename}:{example_id}")
    match = re.match(r"(?P<depth>\d+)hop_", filename)
    depth = int(match.group("depth")) if match else None
    in_context = []
    for key in sorted(k for k in payload if k.startswith("in_context_example")):
        example = payload[key]
        in_context.append(
            {
                "question": _canonical_text(str(example["question"])),
                "query": _canonical_text(str(example["query"])),
                "chain_of_thought": example.get("chain_of_thought", []),
            }
        )
    return {
        "id": f"prontoqa-{Path(filename).stem}-{example_id}",
        "dataset": "prontoqa",
        "split": split,
        "task_type": "nli",
        "answer_space": "binary",
        "context": _canonical_text(str(test_example["question"])),
        "question": _prontoqa_hypothesis(str(test_example["query"])),
        "answer": "True",
        "depth": depth,
        "metadata": {
            "config": Path(filename).stem,
            "source_file": filename,
            "chain_of_thought": test_example.get("chain_of_thought", []),
            "in_context_examples": in_context,
        },
    }


def _normalize_from_parquet(
    dataset_name: str,
    local_name: str,
    record_builder,
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {local_name: {}}
    dataset_root = NLI_RAW_ROOT / local_name
    normalized_root = NLI_NORMALIZED_ROOT / local_name
    normalized_root.mkdir(parents=True, exist_ok=True)
    for config_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for split_dir in sorted(p for p in config_dir.iterdir() if p.is_dir()):
            split = split_dir.name
            out_path = normalized_root / f"{split}.jsonl"
            mode = "a" if out_path.exists() else "w"
            count = 0
            with out_path.open(mode, encoding="utf-8") as handle:
                for parquet_path in sorted(split_dir.glob("*.parquet")):
                    for row in _iter_parquet_rows(parquet_path):
                        record = record_builder(row, split, config_dir.name)
                        _append_jsonl(handle, record)
                        count += 1
            counts[local_name][split] = counts[local_name].get(split, 0) + count
    return counts


def _rewrite_normalized_from_parquet(
    local_name: str,
    record_builder,
) -> dict[str, int]:
    dataset_root = NLI_RAW_ROOT / local_name
    normalized_root = NLI_NORMALIZED_ROOT / local_name
    if normalized_root.exists():
        shutil.rmtree(normalized_root)
    normalized_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    writers: dict[str, Any] = {}
    try:
        for config_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
            for split_dir in sorted(p for p in config_dir.iterdir() if p.is_dir()):
                split = split_dir.name
                if split not in writers:
                    writers[split] = (normalized_root / f"{split}.jsonl").open("w", encoding="utf-8")
                for parquet_path in sorted(split_dir.glob("*.parquet")):
                    for row in _iter_parquet_rows(parquet_path):
                        record = record_builder(row, split, config_dir.name)
                        _append_jsonl(writers[split], record)
                        counts[split] = counts.get(split, 0) + 1
    finally:
        for handle in writers.values():
            handle.close()
    return counts


def _rewrite_single_parquet_dataset(
    local_name: str,
    record_builder,
) -> dict[str, int]:
    dataset_root = NLI_RAW_ROOT / local_name
    normalized_root = NLI_NORMALIZED_ROOT / local_name
    if normalized_root.exists():
        shutil.rmtree(normalized_root)
    normalized_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for config_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for split_dir in sorted(p for p in config_dir.iterdir() if p.is_dir()):
            split = split_dir.name
            out_path = normalized_root / f"{split}.jsonl"
            count = 0
            with out_path.open("w", encoding="utf-8") as handle:
                for parquet_path in sorted(split_dir.glob("*.parquet")):
                    for row in _iter_parquet_rows(parquet_path):
                        record = record_builder(row, split, config_dir.name)
                        _append_jsonl(handle, record)
                        count += 1
            counts[split] = count
    return counts


def _proofwriter_builder(row: dict[str, Any], split: str, config: str) -> dict[str, Any]:
    del config
    return _proofwriter_record(row, split)


def _folio_builder(row: dict[str, Any], split: str, config: str) -> dict[str, Any]:
    del config
    return _folio_record(row, split)


def _clutrr_builder(row: dict[str, Any], split: str, config: str) -> dict[str, Any]:
    return _clutrr_record(row, split, config)


def _rewrite_prontoqa_normalized() -> dict[str, int]:
    pronto_root = NLI_RAW_ROOT / "prontoqa" / "repo"
    normalized_root = NLI_NORMALIZED_ROOT / "prontoqa"
    if normalized_root.exists():
        shutil.rmtree(normalized_root)
    normalized_root.mkdir(parents=True, exist_ok=True)
    handles = {
        split: (normalized_root / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "validation", "test")
    }
    counts = {split: 0 for split in handles}
    try:
        for json_path in sorted(pronto_root.glob("*.json")):
            with json_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            for example_id, example_payload in sorted(payload.items()):
                record = _prontoqa_record(json_path.name, example_id, example_payload)
                _append_jsonl(handles[record["split"]], record)
                counts[record["split"]] += 1
    finally:
        for handle in handles.values():
            handle.close()
    return counts


def write_nli_summary(counts: dict[str, dict[str, int]]) -> None:
    NLI_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# NLI Dataset Preparation Summary",
        "",
        "## Hypothesis",
        "",
        "The compiled Horn-clause circuit should remove multi-hop deduction error from the reasoning path.",
        "That factorizes the task into a learned adapter for NL -> circuit registers and a frozen exact deduction core.",
        "If that factorization is correct, the performance gap versus a standalone LM should widen as proof depth grows.",
        "",
        "## Actions",
        "",
        "- Downloaded ProofWriter, FOLIO, CLUTRR, and PrOntoQA under `/home/data/datasets/nli/phase0_raw`.",
        "- Normalized each dataset into JSONL files under `/home/data/datasets/nli/phase1_normalized`.",
        "- Kept source-specific metadata needed for depth-stratified evaluation and future adapter training.",
        "- Built a shared dataloader/encoder path in `embedded_programs.data.nli` for GPT-2 style train/eval loops.",
        "",
        "## Result Counts",
        "",
        "| Dataset | Train | Validation | Test |",
        "| --- | ---: | ---: | ---: |",
    ]
    for dataset_name in sorted(counts):
        row = counts[dataset_name]
        lines.append(
            f"| {dataset_name} | {row.get('train', 0)} | {row.get('validation', 0)} | {row.get('test', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- ProofWriter keeps the source depth field `QDep` for direct depth-stratified evaluation.",
            "- FOLIO uses the dataset labels `True`, `False`, and `Uncertain`, normalized to `True`, `False`, and `Unknown`.",
            "- CLUTRR is kept as relation classification rather than forcing a noisy binary conversion.",
            "- PrOntoQA is normalized as proof verification with `True` labels and preserved chain-of-thought metadata.",
        ]
    )
    NLI_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_nli_datasets(force: bool = False) -> dict[str, dict[str, int]]:
    _ensure_nli_dirs()

    _download_parquet_dataset(PROOFWRITER_DATASET, "proofwriter", force=force)
    proofwriter_counts = _rewrite_single_parquet_dataset("proofwriter", _proofwriter_builder)

    _download_parquet_dataset(FOLIO_DATASET, "folio", force=force)
    folio_counts = _rewrite_single_parquet_dataset("folio", _folio_builder)

    _download_parquet_dataset(CLUTRR_DATASET, "clutrr", force=force)
    clutrr_counts = _rewrite_normalized_from_parquet("clutrr", _clutrr_builder)

    _copy_snapshot_to_raw(PRONTOQA_DATASET, "prontoqa", force=force)
    prontoqa_counts = _rewrite_prontoqa_normalized()

    counts = {
        "clutrr": clutrr_counts,
        "folio": folio_counts,
        "proofwriter": proofwriter_counts,
        "prontoqa": prontoqa_counts,
    }
    NLI_COUNTS_PATH.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_nli_summary(counts)
    return counts


def iter_nli_records(
    split: str,
    datasets: Sequence[str] | None = None,
    root: Path = NLI_NORMALIZED_ROOT,
) -> Iterable[dict[str, Any]]:
    selected = list(datasets) if datasets else ["proofwriter", "folio", "clutrr", "prontoqa"]
    for dataset_name in selected:
        path = root / dataset_name / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)


def load_nli_records(
    split: str,
    datasets: Sequence[str] | None = None,
    max_records: int | None = None,
    root: Path = NLI_NORMALIZED_ROOT,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in iter_nli_records(split=split, datasets=datasets, root=root):
        records.append(record)
        if max_records is not None and len(records) >= max_records:
            break
    return records


def _truncate_with_budget(
    token_ids: list[int],
    budget: int,
    marker_ids: list[int],
) -> tuple[list[int], bool]:
    if budget < 0:
        return [], True
    if len(token_ids) <= budget:
        return token_ids, False
    if budget <= len(marker_ids):
        return token_ids[:budget], True
    head = max((budget - len(marker_ids)) // 2, 0)
    tail = max(budget - len(marker_ids) - head, 0)
    return token_ids[:head] + marker_ids + token_ids[-tail:] if tail > 0 else token_ids[:head] + marker_ids, True


class NLIDataEncoder:
    def __init__(self, tokenizer: GPT2TokenizerFast, max_seq_len: int = SEQ_LEN):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self._trunc_marker = tokenizer.encode(" ... ", add_special_tokens=False)

    def build_sample(self, record: dict[str, Any]) -> dict[str, Any]:
        dataset = record["dataset"]
        context = _canonical_text(str(record["context"]))
        question = _canonical_text(str(record["question"]))
        answer = _canonical_text(str(record["answer"]))

        prefix_ids = self.tokenizer.encode(f"Dataset: {dataset}\nContext:\n", add_special_tokens=False)
        question_ids = self.tokenizer.encode(f"\nQuestion: {question}", add_special_tokens=False)
        answer_prefix_ids = self.tokenizer.encode("\nAnswer:", add_special_tokens=False)
        answer_ids = self.tokenizer.encode(f" {answer}", add_special_tokens=False)
        eos_id = self.tokenizer.eos_token_id
        context_ids = self.tokenizer.encode(context, add_special_tokens=False)

        reserved = len(prefix_ids) + len(question_ids) + len(answer_prefix_ids) + len(answer_ids) + 1
        context_budget = self.max_seq_len - reserved
        truncated_question = False
        if context_budget < 0:
            question_budget = max(len(question_ids) + context_budget, 0)
            question_ids, truncated_question = _truncate_with_budget(question_ids, question_budget, self._trunc_marker)
            context_budget = 0
        context_ids, truncated_context = _truncate_with_budget(context_ids, context_budget, self._trunc_marker)

        full_ids = prefix_ids + context_ids + question_ids + answer_prefix_ids + answer_ids + [eos_id]
        if len(full_ids) > self.max_seq_len:
            full_ids = full_ids[: self.max_seq_len]
        answer_start = len(prefix_ids) + len(context_ids) + len(question_ids) + len(answer_prefix_ids)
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
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "prediction_positions": prediction_positions,
            "answer_token_ids": full_ids[answer_start:answer_end],
            "num_answer_tokens": max(answer_end - answer_start, 0),
            "dataset": dataset,
            "task_type": record["task_type"],
            "answer_space": record["answer_space"],
            "record_id": record["id"],
            "depth": -1 if record.get("depth") is None else int(record["depth"]),
            "is_nli": 1,
            "truncated_context": int(truncated_context),
            "truncated_question": int(truncated_question),
        }


def build_nli_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * len(chunk),
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * len(chunk),
        "prediction_positions": [],
        "answer_token_ids": [],
        "num_answer_tokens": 0,
        "dataset": "language",
        "task_type": "language_modeling",
        "answer_space": "none",
        "record_id": "language",
        "depth": -1,
        "is_nli": 0,
        "truncated_context": 0,
        "truncated_question": 0,
    }


def collate_nli_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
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
    batch["depth"] = torch.tensor([example["depth"] for example in examples], dtype=torch.long)
    batch["is_nli"] = torch.tensor([example["is_nli"] for example in examples], dtype=torch.bool)
    batch["truncated_context"] = torch.tensor([example["truncated_context"] for example in examples], dtype=torch.bool)
    batch["truncated_question"] = torch.tensor([example["truncated_question"] for example in examples], dtype=torch.bool)
    batch["_meta"] = {
        "dataset": [example["dataset"] for example in examples],
        "task_type": [example["task_type"] for example in examples],
        "answer_space": [example["answer_space"] for example in examples],
        "record_id": [example["record_id"] for example in examples],
    }
    return batch


def move_nli_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


class NLIBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        records: Sequence[dict[str, Any]],
        seed: int,
        language_chunks: torch.Tensor | None = None,
        target_fraction: float = 1.0,
    ):
        if not records and language_chunks is None:
            raise ValueError("NLIBatchGenerator needs records or language chunks")
        self.records = list(records)
        self.rng = random.Random(seed)
        self.encoder = NLIDataEncoder(tokenizer)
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
                examples.append(build_nli_language_example(self.language_source.next_chunk()))
        return collate_nli_examples(examples)


__all__ = [
    "MAX_ANSWER_TOKENS",
    "NLIBatchGenerator",
    "NLI_COUNTS_PATH",
    "NLI_DATA_ROOT",
    "NLI_NORMALIZED_ROOT",
    "NLI_RAW_ROOT",
    "NLI_SUMMARY_PATH",
    "NLIDataEncoder",
    "build_nli_language_example",
    "collate_nli_examples",
    "iter_nli_records",
    "load_nli_records",
    "move_nli_batch",
    "prepare_nli_datasets",
    "write_nli_summary",
]
