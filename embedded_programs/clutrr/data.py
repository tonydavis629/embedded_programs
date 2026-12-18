"""CLUTRR rows for edge and flat readers, with or without path-directed entity markers."""
from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path("data/clutrr")
SPLITS = ("train", "validation", "test")
MARKERS = ("[H]", "[/H]", "[T]", "[/T]")


@dataclass(frozen=True)
class KinshipRow:
    """One supplied CLUTRR row. Edge labels and proof steps are supervision-only fields."""

    id: str
    story: str
    query: tuple[str, str]
    target: str
    path_edges: tuple[tuple[int, int], ...]
    path_matches_gold: bool
    edge_pairs: tuple[tuple[str, str], ...]
    edge_sentences: tuple[str, ...]
    edge_sentence_hits: tuple[bool, ...]
    edge_relations: tuple[str, ...]
    proof_compositions: tuple[tuple[str, str, str], ...]
    split: str

    @property
    def length(self) -> int:
        return len(self.path_edges)

    def edge_inputs(self, markers: bool) -> list[tuple[str, str]]:
        return [edge_input(sentence, head, tail, markers)
                for sentence, (head, tail) in zip(self.edge_sentences, self.edge_pairs)]

    def flat_input(self, markers: bool) -> tuple[str, str]:
        return edge_input(self.story, *self.query, markers)


def _normalize_relation(name: str) -> str:
    return name.replace("neice", "niece")


def _sentences(story: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", story) if part.strip()]


def _mentions(text: str, entity: str) -> bool:
    return f"[{entity}]" in text


def mark_pair(text: str, head: str, tail: str) -> str:
    """Mark a path-directed pair: the requested label is the relation of tail to head."""
    marked = text.replace(f"[{head}]", f"[H] {head} [/H]")
    return marked.replace(f"[{tail}]", f"[T] {tail} [/T]")


def swap_names(text: str, a: str, b: str) -> str:
    """Exchange two bracketed names everywhere; pronouns and relation words stay in place."""
    return re.sub(r"\[([^\]]+)\]", lambda m: f"[{ {a: b, b: a}.get(m.group(1), m.group(1)) }]", text)


def edge_input(sentence: str, head: str, tail: str, markers: bool) -> tuple[str, str]:
    """Tokenizer segment pair for one path edge: the ordered query, then the sentence.

    The query segment always supplies the chain order. With ``markers`` the names in the sentence
    also carry H/T tags, so the reader is told which mention fills which role; without them it
    must bind each query name to its mention and read the role from the sentence itself."""
    query = f"{tail} is {head}'s"
    return query, mark_pair(sentence, head, tail) if markers else sentence


def extract_path(story: str, query: tuple[str, str]) -> list[tuple[str, str]] | None:
    """Text-only chain guess: bracketed names linked when they share a sentence, shortest path
    from the query's first name to its second. Measured against the supplied chain it agrees on
    72% of training and 36% of test rows (multi-relation sentences add shortcut links), which is
    why the readers are given the supplied chain instead; this function only measures that."""
    graph: dict[str, set[str]] = {}
    for sentence in _sentences(story):
        names = list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", sentence)))
        for a in names:
            for b in names:
                if a != b:
                    graph.setdefault(a, set()).add(b)
    start, goal = query
    parent = {start: None}
    frontier = [start]
    while frontier and goal not in parent:
        nxt = []
        for node in frontier:
            for other in sorted(graph.get(node, ())):
                if other not in parent:
                    parent[other] = node
                    nxt.append(other)
        frontier = nxt
    if goal not in parent:
        return None
    chain = [goal]
    while parent[chain[-1]] is not None:
        chain.append(parent[chain[-1]])
    chain.reverse()
    return list(zip(chain[:-1], chain[1:]))


def _proof_compositions(raw: str) -> tuple[tuple[str, str, str], ...]:
    triples = []
    for step in ast.literal_eval(raw):
        for result, operands in step.items():
            triples.append((_normalize_relation(operands[0][1]),
                            _normalize_relation(operands[1][1]),
                            _normalize_relation(result[1])))
    return tuple(triples)


def _load_row(raw: dict[str, str], split: str) -> KinshipRow:
    query = tuple(ast.literal_eval(raw["query"]))
    path = tuple(tuple(edge) for edge in ast.literal_eval(raw["story_edges"]))
    edge_relations = tuple(_normalize_relation(x) for x in ast.literal_eval(raw["edge_types"]))
    entities = [item.rsplit(":", 1)[0] for item in raw["genders"].split(",")]
    if entities[path[0][0]] != query[0] or entities[path[-1][1]] != query[1]:
        raise ValueError(f"path/query direction mismatch in row {raw['id']}")

    sentences = _sentences(raw["story"])
    named = [(entities[u], entities[v]) for u, v in path]
    # Multi-name sentences ("[A] and his wife [B] baked a cake for [C], his daughter") state
    # several relations at once, so the chain is NOT recoverable from co-occurrence (36% of test
    # rows match). Both readers therefore receive the chain skeleton as input; it is disclosed.
    path_matches_gold = extract_path(raw["story"], query) == named
    edge_sentences, hits = [], []
    for head, tail in named:
        matches = [sentence for sentence in sentences
                   if _mentions(sentence, head) and _mentions(sentence, tail)]
        hits.append(bool(matches))
        chosen = matches[0] if matches else raw["story"]
        # A sentence containing two supplied path edges does not isolate this reader decision.
        spans = sum(_mentions(chosen, a) and _mentions(chosen, b) for a, b in named)
        if spans > 1:
            chosen = raw["story"]
        edge_sentences.append(chosen)

    return KinshipRow(
        id=raw["id"], story=raw["story"], query=query,
        target=_normalize_relation(raw["target_text"]), path_edges=path,
        path_matches_gold=path_matches_gold, edge_pairs=tuple(named),
        edge_sentences=tuple(edge_sentences), edge_sentence_hits=tuple(hits),
        edge_relations=edge_relations,
        proof_compositions=_proof_compositions(raw["proof_state"]), split=split,
    )


def load_split(task: str, split: str, root: Path = DATA_ROOT) -> list[KinshipRow]:
    """Load one supplied split. Reader inputs follow the path extracted from the story text;
    ``story_edges``/``edge_types`` are kept for the oracle arm and metrics only."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    path = root / task / f"{split}.csv"
    with path.open(newline="") as handle:
        return [_load_row(row, split) for row in csv.DictReader(handle)]


def load_task(task: str, root: Path = DATA_ROOT) -> dict[str, list[KinshipRow]]:
    return {split: load_split(task, split, root) for split in SPLITS}


def sentence_hit_rate(rows: list[KinshipRow]) -> float:
    return sum(sum(row.edge_sentence_hits) for row in rows) / sum(row.length for row in rows)
