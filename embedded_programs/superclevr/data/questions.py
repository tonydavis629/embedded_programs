"""Question tokenization and deterministic CLEVR parser datasets."""

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from embedded_programs.superclevr.data.census import CLEVR_ROOT, CLOSURE_ROOT, FAMILIES
from embedded_programs.superclevr.program.programs import Program, normalize_program


PAD = "<pad>"
UNK = "<unk>"
_TOKEN = re.compile(r"[a-z0-9]+|[^\w\s]")


def tokenize(question: str) -> tuple[str, ...]:
    """Apply the fixed lowercase word-and-punctuation tokenizer."""

    return tuple(_TOKEN.findall(question.lower()))


@dataclass(frozen=True)
class QuestionVocab:
    tokens: tuple[str, ...]

    @classmethod
    def build(cls, questions: Iterable[str]) -> "QuestionVocab":
        words = sorted({word for question in questions for word in tokenize(question)})
        return cls((PAD, UNK, *words))

    @property
    def indices(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}

    def encode(self, question: str) -> tuple[int, ...]:
        indices = self.indices
        unknown = indices[UNK]
        return tuple(indices.get(word, unknown) for word in tokenize(question))


@dataclass(frozen=True)
class Example:
    question: tuple[int, ...]
    program: Program
    answer: str
    image_index: int


def examples_from_questions(
    questions: Sequence[dict], vocab: QuestionVocab
) -> list[Example]:
    return [
        Example(
            question=vocab.encode(question["question"]),
            program=normalize_program(question["program"]),
            answer=str(question.get("answer", "")),
            image_index=int(question.get("image_index", -1)),
        )
        for question in questions
    ]


def stratified_sample(questions: Sequence[dict], size: int, seed: int) -> list[dict]:
    """Sample exactly ``size`` rows, proportional to question-family counts."""

    if size >= len(questions):
        return list(questions)
    groups: dict[object, list[dict]] = defaultdict(list)
    for question in questions:
        key = question.get("question_family_index", question.get("template_filename"))
        groups[key].append(question)
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    targets = {key: size * len(rows) / len(questions) for key, rows in groups.items()}
    counts = {key: int(target) for key, target in targets.items()}
    remainder = size - sum(counts.values())
    order = sorted(groups, key=lambda key: (targets[key] - counts[key], str(key)), reverse=True)
    for key in order[:remainder]:
        counts[key] += 1
    sampled = [row for key, rows in groups.items() for row in rows[: counts[key]]]
    rng.shuffle(sampled)
    return sampled


def load_questions(path: Path) -> list[dict]:
    with path.open() as f:
        return json.load(f)["questions"]


def load_parser_data(
    *, train_size: int, val_size: int, sample_seed: int, closure_size: int | None = None
) -> tuple[QuestionVocab, list[Example], dict[str, list[Example]]]:
    """Load train and evaluation examples with a train-only vocabulary."""

    all_train_questions = load_questions(CLEVR_ROOT / "questions/CLEVR_train_questions.json")
    vocab = QuestionVocab.build(row["question"] for row in all_train_questions)
    train_questions = stratified_sample(all_train_questions, train_size, sample_seed)
    val_questions = load_questions(CLEVR_ROOT / "questions/CLEVR_val_questions.json")
    val_questions = stratified_sample(val_questions, val_size, sample_seed)
    evaluations = {"clevr_val": examples_from_questions(val_questions, vocab)}
    for family in FAMILIES:
        rows = load_questions(CLOSURE_ROOT / f"{family}_test.json")
        if closure_size is not None:
            rows = stratified_sample(rows, closure_size, sample_seed)
        evaluations[family] = examples_from_questions(rows, vocab)
    return vocab, examples_from_questions(train_questions, vocab), evaluations


def load_val_scenes() -> list[dict]:
    with (CLEVR_ROOT / "scenes/CLEVR_val_scenes.json").open() as f:
        return json.load(f)["scenes"]
