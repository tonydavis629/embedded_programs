"""Program-supervised text baseline: the fine-tune writes the reference program, then the answer, so
the text route receives the same question-side supervision as the program head. The pure pieces are
tested here: the target string, reading the program back from a reply, and appending per-row
assistant prefixes to a left-padded batch."""
import torch

from embedded_programs.superclevr.reader.text_baseline import (
    program_agreement, program_prefix, program_target, with_prefixes)

PROGRAM = ["scene", "filter_color=gray", "unique", "part_of=back wheel", "query_pcolor"]


def test_target_and_prefix_round_trip():
    target = program_target(PROGRAM, "gray")
    assert target == "Program: scene; filter_color=gray; unique; part_of=back wheel; query_pcolor\nAnswer: gray"
    assert program_prefix(target) == "Program: scene; filter_color=gray; unique; part_of=back wheel; query_pcolor\nAnswer:"
    assert program_prefix("I think:\nProgram: scene; count\nAnswer: 3\nConfidence: 0.9") == "Program: scene; count\nAnswer:"
    assert program_prefix("no program here") == "Answer:"        # scores the answer directly


def test_program_agreement_is_exact_token_match():
    reply = program_target(PROGRAM, "gray")
    assert program_agreement(reply, PROGRAM) is True
    assert program_agreement(reply, PROGRAM[:-1] + ["query_psize"]) is False
    assert program_agreement("Answer: gray", PROGRAM) is False


def test_with_prefixes_keeps_left_padding_and_appends_each_row():
    pad = 0
    inputs = {"input_ids": torch.tensor([[pad, pad, 5, 6, 7], [1, 2, 3, 4, 8]]),
              "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]),
              "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 0], [1, 1, 0, 0, 0]]),
              "pixel_values": torch.zeros(2, 3)}
    out = with_prefixes(inputs, [[9, 9, 9], []], pad)
    assert out["input_ids"].tolist() == [[5, 6, 7, 9, 9, 9], [pad, 1, 2, 3, 4, 8]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]]
    assert out["mm_token_type_ids"].tolist() == [[1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0]]
    assert out["pixel_values"] is inputs["pixel_values"]
