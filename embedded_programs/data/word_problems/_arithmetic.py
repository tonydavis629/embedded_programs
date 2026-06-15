from __future__ import annotations

import hashlib
from typing import Any

from datasets import load_dataset

from ._common import (
    ASDIV_DATASET,
    MAX_ARGUMENTS,
    SVAMP_DATASET,
    WORD_PROBLEM_NORMALIZED_ROOT,
    _MIXED_EXPR_RE,
    _build_record,
    _canonical_text,
    _download_mode,
    _normalize_numeric_text,
    _stable_split,
    _write_jsonl,
    _write_raw_dataset,
    extract_numbers,
    parse_answer_unit,
    parse_scalar_answer,
)


def _strip_expression(expr: str) -> str:
    expr = _normalize_numeric_text(expr)
    expr = expr.strip()
    if "=" in expr:
        expr = expr.split("=", 1)[0].strip()
    return expr


def _extract_expression_arguments(expr: str) -> list[dict[str, Any]]:
    values = extract_numbers(expr)
    return [
        {"name": f"x{i + 1}", "value": value, "unit": "", "surface_form": str(value)}
        for i, value in enumerate(values[:MAX_ARGUMENTS])
    ]


def _classify_arithmetic_template(expr: str) -> str | None:
    expr = _strip_expression(expr)
    if not expr or any(ch.isalpha() for ch in expr):
        return None
    has_add = "+" in expr
    has_sub = "-" in expr[1:]
    has_mul = "*" in expr or "x" in expr.lower()
    has_div = "/" in expr
    ops = sum(int(flag) for flag in (has_add, has_sub, has_mul, has_div))
    if ops == 0:
        return None
    if ops > 1 or _MIXED_EXPR_RE.search(expr):
        return "mixed_arithmetic"
    if has_add:
        return "add"
    if has_sub:
        return "sub"
    if has_mul:
        return "mul"
    if has_div:
        return "div"
    return None


def _normalize_asdiv_record(row: dict[str, Any], raw_split: str) -> tuple[dict[str, Any] | None, str | None]:
    body = _canonical_text(str(row.get("body", "")))
    question = _canonical_text(str(row.get("question", "")))
    prompt = _canonical_text(f"{body} {question}".strip())
    if not prompt:
        return None, "empty_question"
    formula = _canonical_text(str(row.get("formula", "")))
    expression = _strip_expression(formula)
    template = _classify_arithmetic_template(expression)
    if template is None:
        return None, "unsupported_formula"
    answer_value, answer_text = parse_scalar_answer(row.get("answer"))
    if answer_value is None:
        return None, "non_numeric_answer"
    record_id = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]
    return (
        _build_record(
            record_id=f"asdiv-{record_id}",
            dataset="asdiv",
            split=_stable_split(f"asdiv:{raw_split}:{record_id}"),
            domain="math",
            question=prompt,
            answer_text=answer_text,
            answer_value=answer_value,
            answer_unit=parse_answer_unit(answer_text),
            program_family="arithmetic",
            program_template=template,
            equation=expression,
            arguments=_extract_expression_arguments(expression),
            metadata={
                "raw_split": raw_split,
                "solution_type": row.get("solution_type"),
                "source_formula": formula,
                "language": "en",
            },
        ),
        None,
    )


def _normalize_svamp_record(row: dict[str, Any], raw_split: str) -> tuple[dict[str, Any] | None, str | None]:
    prompt = _canonical_text(str(row.get("question_concat") or f"{row.get('Body', '')} {row.get('Question', '')}"))
    if not prompt:
        return None, "empty_question"
    equation = _strip_expression(str(row.get("Equation", "")))
    template = _classify_arithmetic_template(equation)
    if template is None:
        return None, "unsupported_formula"
    answer_value, answer_text = parse_scalar_answer(row.get("Answer"))
    if answer_value is None:
        return None, "non_numeric_answer"
    record_id = str(row.get("ID") or hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16])
    return (
        _build_record(
            record_id=f"svamp-{record_id}",
            dataset="svamp",
            split=raw_split,
            domain="math",
            question=prompt,
            answer_text=answer_text,
            answer_value=answer_value,
            answer_unit="",
            program_family="arithmetic",
            program_template=template,
            equation=equation,
            arguments=_extract_expression_arguments(equation),
            metadata={
                "raw_split": raw_split,
                "problem_type": row.get("Type"),
                "source_formula": row.get("Equation"),
                "language": "en",
            },
        ),
        None,
    )


def _prepare_asdiv(force: bool = False) -> tuple[dict[str, int], dict[str, int]]:
    dataset = load_dataset(ASDIV_DATASET, download_mode=_download_mode(force))
    raw_counts: dict[str, int] = {}
    kept = {split: [] for split in ("train", "validation", "test")}
    dropped: dict[str, int] = {}
    for split, data in dataset.items():
        rows = [dict(row) for row in data]
        raw_counts[split] = _write_raw_dataset("asdiv", split, rows)
        for row in rows:
            record, reason = _normalize_asdiv_record(row, split)
            if record is None:
                dropped[reason or "dropped"] = dropped.get(reason or "dropped", 0) + 1
            else:
                kept[record["split"]].append(record)
    counts = {split: _write_jsonl(WORD_PROBLEM_NORMALIZED_ROOT / "asdiv" / f"{split}.jsonl", kept[split]) for split in kept}
    counts["_raw"] = sum(raw_counts.values())
    return counts, dropped


def _prepare_svamp(force: bool = False) -> tuple[dict[str, int], dict[str, int]]:
    dataset = load_dataset(SVAMP_DATASET, download_mode=_download_mode(force))
    raw_counts: dict[str, int] = {}
    kept = {split: [] for split in ("train", "validation", "test")}
    dropped: dict[str, int] = {}
    for split, data in dataset.items():
        rows = [dict(row) for row in data]
        raw_counts[split] = _write_raw_dataset("svamp", split, rows)
        for row in rows:
            normalized_split = "validation" if split == "test" and str(row.get("ID", "")).endswith("holdout") else split
            record, reason = _normalize_svamp_record(row, normalized_split)
            if record is None:
                dropped[reason or "dropped"] = dropped.get(reason or "dropped", 0) + 1
            else:
                kept[record["split"]].append(record)
    if not kept["validation"] and kept["test"]:
        midpoint = max(1, len(kept["test"]) // 3)
        kept["validation"], kept["test"] = kept["test"][:midpoint], kept["test"][midpoint:]
        for record in kept["validation"]:
            record["split"] = "validation"
    counts = {split: _write_jsonl(WORD_PROBLEM_NORMALIZED_ROOT / "svamp" / f"{split}.jsonl", kept[split]) for split in kept}
    counts["_raw"] = sum(raw_counts.values())
    return counts, dropped
