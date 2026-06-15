from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from ._arithmetic import (
    _classify_arithmetic_template,
    _normalize_asdiv_record,
    _normalize_svamp_record,
    _prepare_asdiv,
    _prepare_svamp,
)
from ._gsm8k import (
    _normalize_gsm8k_record,
    _prepare_gsm8k,
)
from ._common import (
    ASDIV_DATASET,
    GSM8K_DATASET,
    MAX_ANSWER_TOKENS,
    MAX_ARGUMENTS,
    PHYSICS_DATASET,
    PROGRAM_FAMILY_TO_ID,
    PROGRAM_TEMPLATE_TO_ID,
    SVAMP_DATASET,
    WORD_PROBLEM_COUNTS_PATH,
    WORD_PROBLEM_DATA_ROOT,
    WORD_PROBLEM_NORMALIZED_ROOT,
    WORD_PROBLEM_RAW_ROOT,
    WORD_PROBLEM_SUMMARY_PATH,
    _canonical_text,
    _ensure_dirs,
    extract_numbers,
    parse_answer_unit,
    parse_scalar_answer,
)
from ._encoding import (
    WordProblemBatchGenerator,
    WordProblemDataEncoder,
    build_word_problem_language_example,
    collate_word_problem_examples,
    move_word_problem_batch,
)
from ._physics import (
    _physics_record,
    _prepare_physics,
)


def write_word_problem_summary(payload: dict[str, Any]) -> None:
    lines = [
        "# Word-Problem Dataset Summary",
        "",
        "- Downloaded and normalized ASDiv, GSM8K, SVAMP, and desimfj/PHYSICS.",
        "- Number words were normalized to digits before encoding.",
        "- Physics rows were filtered to English, scalar-answer, high-school-level problems only, with advanced or quantum material rejected.",
        "",
        "| Dataset | Train | Validation | Test | Raw |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset_name, counts in payload["counts"].items():
        lines.append(
            f"| {dataset_name} | {counts.get('train', 0)} | {counts.get('validation', 0)} | {counts.get('test', 0)} | {counts.get('_raw', counts.get('raw', 0))} |"
        )
    lines.extend(["", "## Drop Reasons", ""])
    for dataset_name, dropped in payload["dropped"].items():
        lines.append(f"### {dataset_name}")
        if not dropped:
            lines.append("- none")
            lines.append("")
            continue
        for reason, count in sorted(dropped.items()):
            lines.append(f"- `{reason}`: {count}")
        lines.append("")
    WORD_PROBLEM_SUMMARY_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def prepare_word_problem_datasets(force: bool = False) -> dict[str, dict[str, int]]:
    _ensure_dirs()
    counts: dict[str, dict[str, int]] = {}
    dropped: dict[str, dict[str, int]] = {}
    for name, fn in (
        ("asdiv", _prepare_asdiv),
        ("gsm8k", _prepare_gsm8k),
        ("svamp", _prepare_svamp),
        ("physics", _prepare_physics),
    ):
        dataset_counts, dataset_dropped = fn(force=force)
        counts[name] = dataset_counts
        dropped[name] = dataset_dropped
    payload = {"counts": counts, "dropped": dropped}
    WORD_PROBLEM_COUNTS_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    write_word_problem_summary(payload)
    return counts


def iter_word_problem_records(
    split: str,
    datasets: Sequence[str] | None = None,
    domains: Sequence[str] | None = None,
    root: Path = WORD_PROBLEM_NORMALIZED_ROOT,
) -> Iterable[dict[str, Any]]:
    dataset_names = list(datasets or ("asdiv", "gsm8k", "svamp", "physics"))
    domain_filter = set(domains or ())
    for dataset_name in dataset_names:
        path = root / dataset_name / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if domain_filter and record.get("domain") not in domain_filter:
                    continue
                yield record


def load_word_problem_records(
    split: str,
    datasets: Sequence[str] | None = None,
    domains: Sequence[str] | None = None,
    root: Path = WORD_PROBLEM_NORMALIZED_ROOT,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in iter_word_problem_records(split=split, datasets=datasets, domains=domains, root=root):
        rows.append(record)
        if max_records is not None and len(rows) >= max_records:
            break
    return rows


__all__ = [
    "ASDIV_DATASET",
    "GSM8K_DATASET",
    "MAX_ARGUMENTS",
    "MAX_ANSWER_TOKENS",
    "PHYSICS_DATASET",
    "PROGRAM_FAMILY_TO_ID",
    "PROGRAM_TEMPLATE_TO_ID",
    "SVAMP_DATASET",
    "WORD_PROBLEM_COUNTS_PATH",
    "WORD_PROBLEM_DATA_ROOT",
    "WORD_PROBLEM_NORMALIZED_ROOT",
    "WORD_PROBLEM_RAW_ROOT",
    "WORD_PROBLEM_SUMMARY_PATH",
    "WordProblemBatchGenerator",
    "WordProblemDataEncoder",
    "build_word_problem_language_example",
    "collate_word_problem_examples",
    "extract_numbers",
    "iter_word_problem_records",
    "load_word_problem_records",
    "move_word_problem_batch",
    "parse_scalar_answer",
    "prepare_word_problem_datasets",
    "write_word_problem_summary",
    "_classify_arithmetic_template",
    "_normalize_asdiv_record",
    "_normalize_gsm8k_record",
    "_normalize_svamp_record",
    "_physics_record",
]
