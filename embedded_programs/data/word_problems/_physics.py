from __future__ import annotations

import hashlib
import json
import shutil
from typing import Any

from huggingface_hub import hf_hub_download

from ._common import (
    PHYSICS_DATASET,
    WORD_PROBLEM_NORMALIZED_ROOT,
    WORD_PROBLEM_RAW_ROOT,
    _DIGIT_RE,
    _TOPIC_TO_FAMILY,
    _build_record,
    _canonical_text,
    _contains_cjk,
    _flatten_answer,
    _looks_english,
    _stable_split,
    _write_jsonl,
    MAX_ARGUMENTS,
    extract_numbers,
    parse_answer_unit,
    parse_scalar_answer,
)

_ADVANCED_PHYSICS_KEYWORDS = {
    "quantum",
    "schrödinger",
    "heisenberg",
    "uncertainty principle",
    "de broglie",
    "wave function",
    "wavefunction",
    "probability density",
    "particle in a box",
    "special relativity",
    "general relativity",
    "relativistic",
    "string theory",
    "dark matter",
    "cosmology",
    "astrophysics",
    "stellar",
    "high-energy",
    "high energy",
    "nuclear",
    "atomic physics",
    "quantum field",
    "superconduct",
    "solid state",
    "plasma",
    "fusion energy",
    "debye-hückel",
    "joule-thomson",
    "joule thomson",
    "activity coefficient",
    "rheology",
    "non-newtonian",
    "microfluidics",
    "geophysical",
    "oceanography",
    "supersonic",
    "turbulence",
    "aberration",
}
_HIGH_SCHOOL_DIFFICULTIES = {"High School and Below"}


def _contains_advanced_physics(text: str) -> bool:
    lower = text.lower()
    return any(keyword in lower for keyword in _ADVANCED_PHYSICS_KEYWORDS)


def _classify_physics_template(text: str, topic: str) -> tuple[str, str] | None:
    lower = text.lower()
    if "ohm" in lower or ("voltage" in lower and "current" in lower and "resistance" in lower):
        return "circuits", "V=IR"
    if "power" in lower and ("voltage" in lower or "current" in lower):
        return "circuits", "P=VI"
    if "polariz" in lower or "malus" in lower:
        return "optics", "malus_law"
    if "focal length" in lower or "lens" in lower or "mirror" in lower:
        return "optics", "thin_lens"
    if "double slit" in lower or "interference fringes" in lower:
        return "optics", "double_slit"
    if "buoyant" in lower or "archimedes" in lower:
        return "fluid", "buoyancy"
    if "hydrostatic pressure" in lower:
        return "fluid", "hydrostatic_pressure"
    if "specific heat" in lower or ("heat capacity" in lower and "temperature" in lower):
        return "thermal", "Q=mcΔT"
    if "latent heat" in lower or "vaporization" in lower or "fusion" in lower:
        return "thermal", "Q=mL"
    if "velocity" in lower or "acceleration" in lower or "displacement" in lower:
        if "0.5" in lower or "half" in lower or "s =" in lower:
            return "kinematics", "s=ut+0.5at^2"
        return "kinematics", "v=u+at"
    if "force" in lower and "mass" in lower and "acceleration" in lower:
        return "dynamics", "F=ma"
    if "momentum" in lower and "mass" in lower and "velocity" in lower:
        return "dynamics", "p=mv"
    if "work" in lower and ("force" in lower or "distance" in lower):
        return "dynamics", "W=Fd"
    if "power" in lower and "work" in lower and "time" in lower:
        return "dynamics", "P=W/t"
    family = _TOPIC_TO_FAMILY.get(topic.lower())
    if family == "thermal":
        return family, "Q=mcΔT"
    return None


def _physics_argument_payload(question: str) -> list[dict[str, Any]]:
    values = extract_numbers(question)
    return [
        {"name": f"x{i + 1}", "value": value, "unit": "", "surface_form": str(value)}
        for i, value in enumerate(values[:MAX_ARGUMENTS])
    ]


def _normalize_physics_record(
    *,
    dataset: str,
    row: dict[str, Any],
    raw_split: str,
    question: str,
    answer_source: Any,
    topic: str,
    metadata: dict[str, Any],
    answer_type: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    question = _canonical_text(question)
    if not question:
        return None, "empty_question"
    if _contains_cjk(question):
        return None, "contains_cjk"
    if not _looks_english(question):
        return None, "non_english"
    if not _DIGIT_RE.search(question):
        return None, "no_number_in_question"
    if _contains_advanced_physics(" ".join((topic, question, str(metadata.get("solution", "")), str(metadata.get("explanation", ""))))):
        return None, "advanced_topic"
    if answer_type is not None and "Numerical" not in answer_type:
        return None, "non_numeric_answer"
    answer_value, answer_text = parse_scalar_answer(answer_source)
    if answer_value is None:
        return None, "non_numeric_answer"
    classifier_text = " ".join(
        [
            question,
            _canonical_text(str(metadata.get("solution", ""))),
            _canonical_text(str(metadata.get("explanation", ""))),
            topic,
        ]
    )
    classification = _classify_physics_template(classifier_text, topic)
    if classification is None:
        return None, "unsupported_formula"
    program_family, program_template = classification
    record_id = str(row.get("id") or hashlib.sha1(question.encode("utf-8")).hexdigest()[:16])
    split = raw_split if raw_split in {"train", "validation", "test"} else _stable_split(f"{dataset}:{raw_split}:{record_id}")
    answer_unit = parse_answer_unit(answer_text)
    return (
        _build_record(
            record_id=f"{dataset}-{record_id}",
            dataset=dataset,
            split=split,
            domain="physics",
            question=question,
            answer_text=answer_text,
            answer_value=answer_value,
            answer_unit=answer_unit,
            program_family=program_family,
            program_template=program_template,
            equation=program_template,
            arguments=_physics_argument_payload(question),
            metadata=metadata | {"raw_split": raw_split, "topic": topic, "language": "en"},
        ),
        None,
    )


def _physics_record(row: dict[str, Any], raw_split: str) -> tuple[dict[str, Any] | None, str | None]:
    language = str(row.get("language", "")).strip().lower()
    if language != "en":
        return None, "non_english"
    difficulty = _canonical_text(str(row.get("difficulty", "")))
    if difficulty not in _HIGH_SCHOOL_DIFFICULTIES:
        return None, "not_high_school"
    answer_type = " ".join(_flatten_answer(row.get("answer_type")))
    return _normalize_physics_record(
        dataset="physics",
        row=row,
        raw_split=_stable_split(f"physics:{row.get('id')}"),
        question=str(row.get("question", "")),
        answer_source=row.get("answer"),
        topic=_canonical_text(str(row.get("domain", ""))),
        metadata={
            "difficulty": difficulty,
            "translate": row.get("translate"),
            "solution": _canonical_text(str(row.get("solution", ""))),
        },
        answer_type=answer_type,
    )


def _prepare_physics(force: bool = False) -> tuple[dict[str, int], dict[str, int]]:
    dataset_dir = WORD_PROBLEM_RAW_ROOT / "physics"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    source_path = hf_hub_download(
        repo_id=PHYSICS_DATASET,
        repo_type="dataset",
        filename="data/test.jsonl",
        force_download=force,
    )
    destination = dataset_dir / "test.jsonl"
    if force or not destination.exists():
        shutil.copy2(source_path, destination)
    kept = {split: [] for split in ("train", "validation", "test")}
    dropped: dict[str, int] = {}
    raw_count = 0
    with destination.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw_count += 1
            row = json.loads(line)
            record, reason = _physics_record(row, "test")
            if record is None:
                dropped[reason or "dropped"] = dropped.get(reason or "dropped", 0) + 1
            else:
                kept[record["split"]].append(record)
    counts = {split: _write_jsonl(WORD_PROBLEM_NORMALIZED_ROOT / "physics" / f"{split}.jsonl", kept[split]) for split in kept}
    counts["_raw"] = raw_count
    return counts, dropped
