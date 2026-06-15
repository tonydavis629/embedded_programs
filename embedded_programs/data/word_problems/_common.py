from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

from datasets import DownloadMode

from embedded_programs.constants import HF_HOME

WORD_PROBLEM_DATA_ROOT = Path("/home/data/datasets/word_problems")
WORD_PROBLEM_RAW_ROOT = WORD_PROBLEM_DATA_ROOT / "phase0_raw"
WORD_PROBLEM_NORMALIZED_ROOT = WORD_PROBLEM_DATA_ROOT / "phase1_normalized"
WORD_PROBLEM_COUNTS_PATH = WORD_PROBLEM_NORMALIZED_ROOT / "counts.json"
WORD_PROBLEM_SUMMARY_PATH = WORD_PROBLEM_NORMALIZED_ROOT / "summary.md"

ASDIV_DATASET = "EleutherAI/asdiv"
GSM8K_DATASET = "openai/gsm8k"
SVAMP_DATASET = "ChilleD/SVAMP"
PHYSICS_DATASET = "desimfj/PHYSICS"

MAX_ANSWER_TOKENS = 24
MAX_ARGUMENTS = 8

PROGRAM_FAMILY_TO_ID = {
    "none": 0,
    "arithmetic": 1,
    "kinematics": 2,
    "dynamics": 3,
    "thermal": 4,
    "circuits": 5,
    "optics": 6,
    "fluid": 7,
}

PROGRAM_TEMPLATE_TO_ID = {
    "none": 0,
    "add": 1,
    "sub": 2,
    "mul": 3,
    "div": 4,
    "mixed_arithmetic": 5,
    "v=u+at": 6,
    "s=ut+0.5at^2": 7,
    "F=ma": 8,
    "p=mv": 9,
    "W=Fd": 10,
    "P=W/t": 11,
    "Q=mcΔT": 12,
    "Q=mL": 13,
    "V=IR": 14,
    "P=VI": 15,
    "thin_lens": 16,
    "malus_law": 17,
    "double_slit": 18,
    "buoyancy": 19,
    "hydrostatic_pressure": 20,
}

_DIGIT_RE = re.compile(r"\d")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
_LATEX_CMD_RE = re.compile(r"\\(?:mathrm|text|operatorname)\{([^{}]*)\}")
_LATEX_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_UNIT_IN_PARENS_RE = re.compile(r"\(([^()]*)\)\s*$")
_WHITESPACE_RE = re.compile(r"\s+")
_MIXED_EXPR_RE = re.compile(r"[+\-*/].*[+\-*/]")
_NUMBER_UNIT_RE = re.compile(
    r"(?<=\d)(?=(?:cm|mm|km|m|kg|g|mol|pa|kpa|mpa|j|kj|l|ml|v|a|s|h|n|w|hz|ev|atm|ohm|ohms|degrees)\b)",
    flags=re.IGNORECASE,
)
_TOPIC_TO_FAMILY = {
    "thermodynamics": "thermal",
    "electromagnetism": "circuits",
    "optics": "optics",
    "fluid mechanics": "fluid",
    "mechanics": "kinematics",
}
_NUMBER_WORD_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_NUMBER_WORD_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
}
_NUMBER_WORD_TOKENS = set(_NUMBER_WORD_UNITS) | set(_NUMBER_WORD_TENS) | set(_NUMBER_WORD_SCALES) | {"and"}
_NUMBER_WORD_SPAN_RE = re.compile(
    r"\b(?:"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million"
    r")(?:[-\s]+(?:and[-\s]+)?(?:"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million"
    r"))*\b",
    flags=re.IGNORECASE,
)


def _ensure_dirs() -> None:
    for path in (HF_HOME, WORD_PROBLEM_RAW_ROOT, WORD_PROBLEM_NORMALIZED_ROOT):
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


def _stable_split(key: str) -> str:
    bucket = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return "train"
    if bucket == 8:
        return "validation"
    return "test"


def _canonical_text(text: str) -> str:
    normalized = _strip_latex_markup(text.replace("\n", " ").strip())
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return _replace_number_words(normalized)


def _strip_latex_markup(text: str) -> str:
    normalized = str(text)
    while True:
        updated = _LATEX_FRAC_RE.sub(r"\1/\2", normalized)
        if updated == normalized:
            break
        normalized = updated
    normalized = _LATEX_CMD_RE.sub(r"\1", normalized)
    replacements = {
        "$": "",
        "\\times": " x ",
        "\\cdot": " * ",
        "\\,": " ",
        "\\;": " ",
        "\\:": " ",
        "\\!": "",
        "\\left": "",
        "\\right": "",
        "\\(": "",
        "\\)": "",
        "\\[": "",
        "\\]": "",
        "\\circ": " degrees",
        "\\phi": "phi",
        "\\theta": "theta",
        "\\lambda": "lambda",
        "\\Delta": "Delta",
        "\\delta": "delta",
        "\\mu": "mu",
        "\\nu": "nu",
        "\\omega": "omega",
        "\\alpha": "alpha",
        "\\beta": "beta",
        "\\pi": "pi",
        "\\boxed": "",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    normalized = normalized.replace("{", "").replace("}", "")
    normalized = _NUMBER_UNIT_RE.sub(" ", normalized)
    return normalized


def _words_to_number(phrase: str) -> int | None:
    tokens = phrase.lower().replace("-", " ").split()
    if not tokens or all(token == "and" for token in tokens):
        return None
    total = 0
    current = 0
    seen = False
    for token in tokens:
        if token == "and":
            continue
        if token in _NUMBER_WORD_UNITS:
            current += _NUMBER_WORD_UNITS[token]
            seen = True
            continue
        if token in _NUMBER_WORD_TENS:
            current += _NUMBER_WORD_TENS[token]
            seen = True
            continue
        if token == "hundred":
            if current == 0:
                current = 1
            current *= 100
            seen = True
            continue
        scale = _NUMBER_WORD_SCALES.get(token)
        if scale is not None:
            if current == 0:
                current = 1
            total += current * scale
            current = 0
            seen = True
            continue
        return None
    if not seen:
        return None
    return total + current


def _replace_number_words(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        phrase = match.group(0)
        value = _words_to_number(phrase)
        if value is None:
            return phrase
        return str(value)

    return _NUMBER_WORD_SPAN_RE.sub(repl, text)


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _looks_english(text: str) -> bool:
    if not text or _contains_cjk(text):
        return False
    chars = [ch for ch in text if ch.isalpha()]
    if not chars:
        return False
    latin = sum(1 for ch in chars if "a" <= ch.lower() <= "z")
    return latin / len(chars) >= 0.85


def _flatten_answer(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, list):
        items: list[str] = []
        for entry in value:
            items.extend(_flatten_answer(entry))
        return items
    return [str(value)]


def _normalize_numeric_text(text: str) -> str:
    normalized = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00d7", "x")
    normalized = _LATEX_CMD_RE.sub(r"\1", normalized)
    normalized = normalized.replace("\\times", "x")
    normalized = normalized.replace("\\,", "")
    normalized = normalized.replace("$", "")
    normalized = normalized.replace("{", "")
    normalized = normalized.replace("}", "")
    normalized = re.sub(r"\s*x\s*10\^\s*([-+]?\d+)", r"e\1", normalized)
    normalized = re.sub(r"\b10\^\s*([-+]?\d+)\b", r"1e\1", normalized)
    return normalized


def _number_from_token(token: str) -> int | float | None:
    cleaned = _normalize_numeric_text(token).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        decimal_value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if decimal_value == decimal_value.to_integral_value():
        return int(decimal_value)
    return float(decimal_value)


def extract_numbers(text: str) -> list[float]:
    boxed = _extract_boxed_segments(text)
    search_space = boxed if boxed else [text]
    numbers: list[float] = []
    for segment in search_space:
        for match in _NUMBER_RE.findall(_normalize_numeric_text(segment)):
            value = _number_from_token(match)
            if value is not None:
                numbers.append(value)
    return numbers


def _extract_boxed_segments(text: str) -> list[str]:
    segments: list[str] = []
    marker = r"\boxed{"
    index = 0
    while True:
        start = text.find(marker, index)
        if start < 0:
            break
        cursor = start + len(marker)
        depth = 1
        chars: list[str] = []
        while cursor < len(text) and depth > 0:
            char = text[cursor]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    cursor += 1
                    break
            if depth > 0:
                chars.append(char)
            cursor += 1
        if chars:
            segments.append("".join(chars))
        index = cursor
    return segments


def _canonicalize_scalar(value: float) -> int | float:
    rounded = round(value)
    if abs(value - rounded) < 1e-9:
        return int(rounded)
    return float(value)


def parse_scalar_answer(value: Any) -> tuple[int | float | None, str]:
    texts = [_canonical_text(item) for item in _flatten_answer(value) if _canonical_text(item)]
    if not texts:
        return None, ""
    joined = " | ".join(texts)
    if len(texts) == 1:
        numbers = extract_numbers(texts[0])
        if not numbers:
            return None, joined
        return _canonicalize_scalar(numbers[-1]), joined
    numbers = extract_numbers(joined)
    if len(numbers) != 1:
        return None, joined
    return _canonicalize_scalar(numbers[0]), joined


def parse_answer_unit(answer_text: str) -> str:
    match = _UNIT_IN_PARENS_RE.search(answer_text)
    if match:
        return _canonical_text(match.group(1))
    return ""


def _build_record(
    *,
    record_id: str,
    dataset: str,
    split: str,
    domain: str,
    question: str,
    answer_text: str,
    answer_value: int | float,
    answer_unit: str,
    program_family: str,
    program_template: str,
    equation: str,
    arguments: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": record_id,
        "dataset": dataset,
        "split": split,
        "domain": domain,
        "question": question,
        "answer_text": answer_text,
        "answer_value": answer_value,
        "answer_unit": answer_unit,
        "program_family": program_family,
        "program_template": program_template,
        "equation": equation,
        "arguments": arguments[:MAX_ARGUMENTS],
        "metadata": metadata,
    }


def _download_mode(force: bool) -> DownloadMode | None:
    return DownloadMode.FORCE_REDOWNLOAD if force else None


def _write_raw_dataset(dataset_name: str, split: str, rows: Iterable[dict[str, Any]]) -> int:
    path = WORD_PROBLEM_RAW_ROOT / dataset_name / f"{split}.jsonl"
    return _write_jsonl(path, rows)
