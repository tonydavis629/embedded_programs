"""Markers-off inputs, the name-swap contrast, and the compiled sentence table."""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from embedded_programs.clutrr.algebra import (
    EDGE_RELATIONS, GENDERS, STATED_RELATIONS, KinshipAlgebra,
)
from embedded_programs.clutrr.data import MARKERS, edge_input, swap_names
from embedded_programs.clutrr.reader import EdgeReading, contrast_loss
from tests.resources import needs_clutrr_rules

SENTENCES = [
    ("[Ashley]'s daughter, [Lillian], asked her mom to read her a story.", "Ashley", "Lillian"),
    ("[Nicholas]'s sister [Lillian] asked him for some help planting her garden.", "Lillian", "Nicholas"),
    ("[Dale] and his sister [Nancy] are decorating for a party with [Louise].", "Dale", "Nancy"),
]


def test_swap_names_exchanges_only_the_pair():
    text, a, b = SENTENCES[2]
    swapped = swap_names(text, a, b)
    assert swapped == "[Nancy] and his sister [Dale] are decorating for a party with [Louise]."
    assert swap_names(swapped, a, b) == text


def test_markers_off_input_keeps_brackets_and_supplies_chain_order():
    text, head, tail = SENTENCES[1]
    query, sentence = edge_input(text, head, tail, markers=False)
    assert query == "Nicholas is Lillian's"
    assert sentence == text and not any(tag in sentence for tag in MARKERS)
    _, marked = edge_input(text, head, tail, markers=True)
    assert "[T] Nicholas [/T]'s sister [H] Lillian [/H]" in marked


def _planted(sentences, systematic: bool) -> EdgeReading:
    """Rule readers. The systematic one reads the possessor from its position (before ``'s``,
    else first mention) and the relation from the word; the tangled one keys direction on the
    head name and relation on which name comes first, so its beliefs are tied to fillers."""
    dirs, stated = [], []
    for text, head, tail in sentences:
        word = next(w for w in re.findall(r"[a-z]+", text) if w in STATED_RELATIONS)
        first = re.findall(r"\[([^\]]+)\]", text)[0]
        possessive = re.search(r"\[([^\]]+)\]'s", text)
        possessor = possessive.group(1) if possessive else first
        if systematic:
            direction = 0 if possessor == head else 1
            relation = STATED_RELATIONS.index(word)
        else:
            direction = len(head) % 2
            relation = (STATED_RELATIONS.index(word) + (first == head)) % len(STATED_RELATIONS)
        dirs.append(direction)
        stated.append(relation)
    parts = {"dir": F.one_hot(torch.tensor(dirs), 2).float() * 0.98 + 0.01,
             "stated": F.one_hot(torch.tensor(stated), len(STATED_RELATIONS)).float() * 0.98 + 0.01}
    return EdgeReading(parts["stated"][:, :len(EDGE_RELATIONS)], parts)


def test_contrast_is_zero_for_systematic_reader_and_positive_for_tangled_reader():
    swapped = [(swap_names(text, head, tail), head, tail) for text, head, tail in SENTENCES]
    systematic = contrast_loss(_planted(SENTENCES, True), _planted(swapped, True))
    tangled = contrast_loss(_planted(SENTENCES, False), _planted(swapped, False))
    assert systematic.item() < 1e-6
    assert tangled.item() > 1.0


@needs_clutrr_rules
def test_sentence_table_round_trips_every_gold_edge_label():
    algebra = KinshipAlgebra()
    table = algebra.sentence_table()
    for s, stated in enumerate(STATED_RELATIONS):
        for g, gender in enumerate(GENDERS):
            forward = table[0, g, s]
            reverse = table[1, g, s]
            if stated in algebra.edge_index:
                assert forward.argmax().item() == algebra.edge_index[stated] and forward.sum() == 1
            else:
                assert forward.sum() == 0
            inverse = algebra.inverse[stated, gender]
            if inverse in algebra.edge_index:
                assert reverse.argmax().item() == algebra.edge_index[inverse] and reverse.sum() == 1
                # Inverting back with the gender carried by the stated word returns the word.
                own_gender = algebra.name_info[stated][1]
                assert algebra.inverse[inverse, own_gender] == stated
            else:
                assert stated in ("aunt", "uncle") and reverse.sum() == 0


def test_markers_off_rows_keep_both_names_in_the_sentence(clutrr):
    rows = clutrr["train"][:500]
    for row in rows:
        for (query, sentence), (head, tail) in zip(row.edge_inputs(False), row.edge_pairs):
            assert f"[{head}]" in sentence and f"[{tail}]" in sentence
            assert query == f"{tail} is {head}'s"
            assert not any(tag in sentence for tag in MARKERS)
