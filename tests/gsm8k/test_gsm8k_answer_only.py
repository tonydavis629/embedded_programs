"""Behavior tests for the answer-only real-word-problem loader.

The claim this loader has to make good on is negative: nothing about the gold reasoning
chain may reach a sample or influence which samples exist. These tests check exactly that,
plus the two positive properties the executor depends on — the prompt stops at
``Answer:``, and the leaves are the numbers the compiled extractor finds in the prompt.
"""
from __future__ import annotations

import pytest
import torch

from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.gsm8k.data.answer_only import AnswerOnlyWPDataset

MODEL = "models/qwen35_4b"
RECORDS = [
    {"question": "Ann has 12 apples and buys 8 more. How many apples does she have?",
     "answer_value": 20},
    {"question": "A box holds 6 pens. Bo buys 4 boxes and gives away 3 pens. How many left?",
     "answer_value": 21},
    {"question": "There are 5 birds.", "answer_value": 5},          # one number -> rejected
]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception as exc:                                        # model not on this host
        pytest.skip(f"tokenizer unavailable: {exc}")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _ds(records, tokenizer):
    return AnswerOnlyWPDataset(records, tokenizer, max_operands=16, n_slots=26)


def test_sample_carries_no_program_information(tokenizer):
    ds = _ds(RECORDS, tokenizer)
    assert len(ds) == 2                                             # the 1-number row is dropped
    for s in ds.samples:
        # ``template`` is the question with names and numbers blanked — problem shape for
        # grouping siblings, derived from the prompt alone and carrying no program content.
        # ``twin_ids`` is the same question with different digits: a second unlabelled
        # prompt, never an answer and never a program.
        assert set(s) == {"input_ids", "twin_ids", "gold_m", "gold_e", "num_operands",
                          "question", "template"}
        assert not any(ch.isdigit() for ch in s["template"])


def test_the_twin_is_a_prompt_and_carries_no_answer(tokenizer):
    """The twin's own answer is never computed, so nothing about it can leak a label: it
    exists only to be read a second time and compared."""
    ds = _ds(RECORDS, tokenizer)
    for s in ds.samples:
        if s["twin_ids"] is None:
            continue
        text = tokenizer.decode(s["twin_ids"], skip_special_tokens=True)
        assert text.rstrip().endswith("Answer:")
        assert s["twin_ids"] != s["input_ids"]


def test_prompt_stops_at_answer_and_excludes_the_solution(tokenizer):
    ds = _ds(RECORDS, tokenizer)
    text = tokenizer.decode(ds.samples[0]["input_ids"], skip_special_tokens=True)
    assert text.rstrip().endswith("Answer:")
    assert text.startswith(RECORDS[0]["question"])
    # nothing beyond the question and the anchor is in context
    assert text.rstrip() == RECORDS[0]["question"] + "\nAnswer:"


def test_gold_chain_cannot_change_the_dataset(tokenizer):
    """Adding GSM8K's worked solution to a record must not alter a single sample."""
    chained = [dict(r, answer="Ann has 12+8 = <<12+8=20>>20 apples.\n#### 20") for r in RECORDS]
    plain, withchain = _ds(RECORDS, tokenizer), _ds(chained, tokenizer)
    assert [s["input_ids"] for s in plain.samples] == [s["input_ids"] for s in withchain.samples]
    assert plain.n_rejected == withchain.n_rejected


def test_leaves_are_the_numbers_the_compiled_extractor_finds(tokenizer):
    ds = _ds(RECORDS, tokenizer)
    extractor = ArithNumberExtractor(tokenizer, max_operands=16, n_slots=26)
    batch = ds.collate(ds.samples)
    _, leaf_m, leaf_e, n_ops = extractor(batch["input_ids"])
    assert n_ops.tolist() == batch["num_operands"].tolist()
    assert leaf_m[0, :2].tolist() == [12, 8]
    assert leaf_m[1, :3].tolist() == [6, 4, 3]
    assert torch.equal(leaf_e[:, :3], torch.zeros(2, 3, dtype=leaf_e.dtype))


def test_answer_value_becomes_the_only_label(tokenizer):
    ds = _ds(RECORDS, tokenizer)
    batch = ds.collate(ds.samples)
    assert batch["gold_m"].tolist() == [2, 21]                      # 20 canonicalizes to 2e1
    assert batch["gold_e"].tolist() == [1, 0]
