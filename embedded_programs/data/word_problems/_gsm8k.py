from __future__ import annotations

import hashlib
import re
from typing import Any

from datasets import load_dataset

from ._common import (
    GSM8K_DATASET,
    MAX_ARGUMENTS,
    WORD_PROBLEM_NORMALIZED_ROOT,
    _build_record,
    _canonical_text,
    _download_mode,
    _stable_split,
    _write_jsonl,
    _write_raw_dataset,
    extract_numbers,
)
from ._arithmetic import (
    _classify_arithmetic_template,
    _extract_expression_arguments,
    _strip_expression,
)

# GSM8K annotates intermediate steps as <<expr=result>>
_CALC_ANNOTATION_RE = re.compile(r"<<([^<>]+?)=([^<>]+?)>>")


def _extract_final_answer(answer_field: str) -> int | None:
    """Extract the integer after #### in a GSM8K answer string."""
    if "####" not in answer_field:
        return None
    after = answer_field.split("####")[-1].strip()
    # Remove commas from numbers like "1,234"
    after = after.replace(",", "")
    try:
        value = float(after)
    except ValueError:
        return None
    rounded = round(value)
    if abs(value - rounded) > 0.01:
        return None  # non-integer answer
    return rounded


def _extract_equation_from_annotations(answer_field: str) -> str | None:
    """Extract the last <<expression=result>> annotation as the top-level equation.

    Many GSM8K problems have multi-step reasoning. We take the *last*
    annotation which typically computes the final answer.
    """
    matches = _CALC_ANNOTATION_RE.findall(answer_field)
    if not matches:
        return None
    # Last annotation is the final computation
    expr, _ = matches[-1]
    return expr.strip()


def _normalize_gsm8k_record(
    row: dict[str, Any],
    raw_split: str,
) -> tuple[dict[str, Any] | None, str | None]:
    question = _canonical_text(str(row.get("question", "")))
    if not question:
        return None, "empty_question"

    answer_field = str(row.get("answer", ""))
    answer_int = _extract_final_answer(answer_field)
    if answer_int is None:
        return None, "non_integer_answer"
    if answer_int < 0:
        return None, "negative_answer"

    equation = _extract_equation_from_annotations(answer_field)
    if equation is None:
        return None, "no_equation"

    expression = _strip_expression(equation)
    template = _classify_arithmetic_template(expression)
    if template is None:
        return None, "unsupported_formula"

    arguments = _extract_expression_arguments(expression)
    if len(arguments) < 2 or len(arguments) > MAX_ARGUMENTS:
        return None, "bad_operand_count"

    # Verify all arguments are non-negative integers
    for arg in arguments:
        v = arg["value"]
        if v != int(v) or v < 0:
            return None, "non_integer_operand"

    record_id = hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]
    split = _stable_split(f"gsm8k:{raw_split}:{record_id}")

    return (
        _build_record(
            record_id=f"gsm8k-{record_id}",
            dataset="gsm8k",
            split=split,
            domain="math",
            question=question,
            answer_text=str(answer_int),
            answer_value=answer_int,
            answer_unit="",
            program_family="arithmetic",
            program_template=template,
            equation=expression,
            arguments=arguments,
            metadata={
                "raw_split": raw_split,
                "source_equation": equation,
                "language": "en",
            },
        ),
        None,
    )


def _prepare_gsm8k(force: bool = False) -> tuple[dict[str, int], dict[str, int]]:
    dataset = load_dataset(GSM8K_DATASET, "main", download_mode=_download_mode(force))
    raw_counts: dict[str, int] = {}
    kept: dict[str, list[dict[str, Any]]] = {s: [] for s in ("train", "validation", "test")}
    dropped: dict[str, int] = {}

    for split, data in dataset.items():
        rows = [dict(row) for row in data]
        raw_counts[split] = _write_raw_dataset("gsm8k", split, rows)
        for row in rows:
            record, reason = _normalize_gsm8k_record(row, split)
            if record is None:
                dropped[reason or "dropped"] = dropped.get(reason or "dropped", 0) + 1
            else:
                kept[record["split"]].append(record)

    # GSM8K only has train/test — use stable hash split to create validation
    counts = {
        s: _write_jsonl(WORD_PROBLEM_NORMALIZED_ROOT / "gsm8k" / f"{s}.jsonl", kept[s])
        for s in kept
    }
    counts["_raw"] = sum(raw_counts.values())
    return counts, dropped
