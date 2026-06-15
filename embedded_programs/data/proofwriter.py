from __future__ import annotations

import json
import re
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VAR_SYMBOL = "__VAR__"
PROOFWRITER_ROOT = Path("/home/data/datasets/nli/phase1_normalized/proofwriter")
BINARY_VERBS = ("chase", "eat", "like", "need", "see", "visit")
_BINARY_VERB_RE = "|".join(sorted(BINARY_VERBS, key=len, reverse=True))

_UNARY_RE = re.compile(r"^(?P<subj>.+?) (?P<copula>is|are) (?P<neg>not )?(?P<pred>[a-z]+)$", re.IGNORECASE)
_BINARY_NEG_RE = re.compile(
    rf"^(?P<subj>.+?) (?P<aux>does|do) not (?P<verb>{_BINARY_VERB_RE})s? (?P<obj>.+)$",
    re.IGNORECASE,
)
_BINARY_POS_RE = re.compile(rf"^(?P<subj>.+?) (?P<verb>{_BINARY_VERB_RE})s? (?P<obj>.+)$", re.IGNORECASE)
_GENERIC_RULE_RE = re.compile(
    r"^(?:all )?(?P<ants>.+?) (?P<kind>people|things) are (?P<neg>not )?(?P<cons>[a-z]+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PWAtom:
    relation: str
    subject: str
    obj: str | None = None
    negated: bool = False

    def flip(self) -> "PWAtom":
        return PWAtom(relation=self.relation, subject=self.subject, obj=self.obj, negated=not self.negated)


@dataclass(frozen=True)
class PWRule:
    antecedents: tuple[PWAtom, ...]
    consequent: PWAtom


@dataclass(frozen=True)
class PWProblem:
    name: str
    facts: tuple[PWAtom, ...]
    rules: tuple[PWRule, ...]
    query: PWAtom
    label: str
    depth: int | None


def _normalize_term(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _maybe_variable(text: str) -> str:
    term = _normalize_term(text)
    if term in {"someone", "something", "they", "it"}:
        return VAR_SYMBOL
    return term


def _split_sentences(text: str) -> list[str]:
    return [sentence.strip().rstrip(".") for sentence in text.split(". ") if sentence.strip()]


def _split_descriptors(text: str) -> list[str]:
    normalized = _normalize_term(text)
    normalized = normalized.replace(", and ", ", ")
    normalized = normalized.replace(" and ", ", ")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _normalize_binary_verb(verb: str) -> str:
    lowered = _normalize_term(verb)
    if lowered.endswith("es") and lowered[:-2] in BINARY_VERBS:
        return lowered[:-2]
    if lowered.endswith("s") and lowered[:-1] in BINARY_VERBS:
        return lowered[:-1]
    return lowered


def _looks_like_atom(text: str) -> bool:
    sentence = text.strip().rstrip(".")
    return bool(
        _UNARY_RE.match(sentence)
        or _BINARY_NEG_RE.match(sentence)
        or _BINARY_POS_RE.match(sentence)
    )


def _split_if_antecedents(text: str) -> list[str]:
    parts = [part.strip() for part in text.split(" and ")]
    if len(parts) <= 1:
        return parts
    if all(_looks_like_atom(part) for part in parts):
        return parts

    match = _UNARY_RE.match(parts[0])
    if match:
        subject = match.group("subj")
        copula = match.group("copula")
        descriptors = [parts[0].split(f" {copula} ", 1)[1], *parts[1:]]
        return [f"{subject} {copula} {descriptor}" for descriptor in descriptors]
    return parts


def parse_atom(text: str) -> PWAtom:
    sentence = text.strip().rstrip(".")

    match = _UNARY_RE.match(sentence)
    if match:
        return PWAtom(
            relation=_normalize_term(match.group("pred")),
            subject=_maybe_variable(match.group("subj")),
            obj=None,
            negated=bool(match.group("neg")),
        )

    match = _BINARY_NEG_RE.match(sentence)
    if match:
        return PWAtom(
            relation=_normalize_binary_verb(match.group("verb")),
            subject=_maybe_variable(match.group("subj")),
            obj=_maybe_variable(match.group("obj")),
            negated=True,
        )

    match = _BINARY_POS_RE.match(sentence)
    if match:
        return PWAtom(
            relation=_normalize_binary_verb(match.group("verb")),
            subject=_maybe_variable(match.group("subj")),
            obj=_maybe_variable(match.group("obj")),
            negated=False,
        )

    raise ValueError(f"Unsupported atom: {text!r}")


def parse_rule(text: str) -> PWRule:
    sentence = text.strip().rstrip(".")
    lowered = sentence.lower()
    if lowered.startswith("if "):
        lhs, rhs = sentence[3:].split(" then ", maxsplit=1)
        antecedents = tuple(parse_atom(part) for part in _split_if_antecedents(lhs))
        return PWRule(antecedents=antecedents, consequent=parse_atom(rhs))

    match = _GENERIC_RULE_RE.match(sentence)
    if not match:
        raise ValueError(f"Unsupported rule: {text!r}")

    antecedents = tuple(
        PWAtom(
            relation=descriptor.removeprefix("not ").strip(),
            subject=VAR_SYMBOL,
            obj=None,
            negated=descriptor.startswith("not "),
        )
        for descriptor in _split_descriptors(match.group("ants"))
    )
    consequent = PWAtom(
        relation=_normalize_term(match.group("cons")),
        subject=VAR_SYMBOL,
        obj=None,
        negated=bool(match.group("neg")),
    )
    return PWRule(antecedents=antecedents, consequent=consequent)


@lru_cache(maxsize=200_000)
def _parse_cached(name: str, context: str, question: str, answer: str, depth: int | None) -> PWProblem:
    facts: list[PWAtom] = []
    rules: list[PWRule] = []
    for sentence in _split_sentences(context):
        lowered = sentence.lower()
        if lowered.startswith("if ") or " people are " in lowered or " things are " in lowered:
            rules.append(parse_rule(sentence))
        else:
            facts.append(parse_atom(sentence))
    return PWProblem(
        name=name,
        facts=tuple(facts),
        rules=tuple(rules),
        query=parse_atom(question),
        label=answer,
        depth=depth,
    )


def parse_proofwriter_record(record: dict) -> PWProblem:
    return _parse_cached(
        str(record["id"]),
        str(record["context"]),
        str(record["question"]),
        str(record["answer"]),
        record.get("depth"),
    )


def _constants_from_atom(atom: PWAtom) -> set[str]:
    constants = set()
    if atom.subject != VAR_SYMBOL:
        constants.add(atom.subject)
    if atom.obj is not None and atom.obj != VAR_SYMBOL:
        constants.add(atom.obj)
    return constants


def _domain(problem: PWProblem) -> list[str]:
    constants = set()
    for atom in problem.facts:
        constants.update(_constants_from_atom(atom))
    for rule in problem.rules:
        for atom in rule.antecedents:
            constants.update(_constants_from_atom(atom))
        constants.update(_constants_from_atom(rule.consequent))
    constants.update(_constants_from_atom(problem.query))
    return sorted(constants)


def _ground_atom(atom: PWAtom, constant: str | None) -> PWAtom:
    if constant is None:
        return atom
    subject = constant if atom.subject == VAR_SYMBOL else atom.subject
    obj = constant if atom.obj == VAR_SYMBOL else atom.obj
    return PWAtom(relation=atom.relation, subject=subject, obj=obj, negated=atom.negated)


def solve_problem(problem: PWProblem) -> str:
    facts = set(problem.facts)
    domain = _domain(problem)

    changed = True
    while changed:
        changed = False
        for rule in problem.rules:
            constants = domain if any(
                atom.subject == VAR_SYMBOL or atom.obj == VAR_SYMBOL
                for atom in (*rule.antecedents, rule.consequent)
            ) else [None]
            for constant in constants:
                grounded_ants = tuple(_ground_atom(atom, constant) for atom in rule.antecedents)
                if all(atom in facts for atom in grounded_ants):
                    consequent = _ground_atom(rule.consequent, constant)
                    if consequent not in facts:
                        facts.add(consequent)
                        changed = True

    if problem.query in facts:
        return "True"
    if problem.query.flip() in facts:
        return "False"
    return "Unknown"


def load_proofwriter_records(split: str, max_records: int | None = None) -> list[dict]:
    path = PROOFWRITER_ROOT / f"{split}.jsonl"
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
            if max_records is not None and len(records) >= max_records:
                break
    return records


def iter_proofwriter_records(split: str) -> Iterable[dict]:
    path = PROOFWRITER_ROOT / f"{split}.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


__all__ = [
    "PROOFWRITER_ROOT",
    "PWAtom",
    "PWProblem",
    "PWRule",
    "iter_proofwriter_records",
    "load_proofwriter_records",
    "parse_atom",
    "parse_proofwriter_record",
    "parse_rule",
    "solve_problem",
]
