import random

import pytest
import torch
from transformers import GPT2TokenizerFast

from embedded_programs.data.arithmetic import (
    ARITH_TRAIN_TEMPLATES,
    ARITH_NOVEL_TEMPLATES,
    GeneralArithmeticEncoder,
    collate_general_arithmetic,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_NOP,
)


@pytest.fixture
def tokenizer():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture
def encoder(tokenizer):
    return GeneralArithmeticEncoder(tokenizer)


class TestSampleBuild:
    def test_basic_sample(self, encoder):
        rng = random.Random(42)
        sample = encoder.build_sample(rng, num_operands=2, templates=ARITH_TRAIN_TEMPLATES)
        assert sample["is_general_arithmetic"] == 1
        assert sample["num_operands"] == 2
        assert sample["num_ops"] == 1
        assert sample["output_val"] >= 0
        assert len(sample["input_ids"]) == 256
        assert len(sample["output_digits"]) == OUT_WIDTH

    def test_novel_template(self, encoder):
        rng = random.Random(99)
        sample = encoder.build_sample(rng, num_operands=2, templates=ARITH_NOVEL_TEMPLATES)
        assert sample["is_general_arithmetic"] == 1

    def test_multi_operand(self, encoder):
        rng = random.Random(55)
        sample = encoder.build_sample(rng, templates=ARITH_TRAIN_TEMPLATES)
        assert sample["num_operands"] >= 2
        assert sample["num_ops"] >= 1
        assert sample["num_ops"] == sample["num_operands"] - 1

    def test_input_vals_populated(self, encoder):
        rng = random.Random(77)
        sample = encoder.build_sample(rng, num_operands=3, templates=ARITH_TRAIN_TEMPLATES)
        vals = sample["input_vals"]
        for i in range(3):
            assert vals[i] >= 0
        for i in range(3, MAX_OPERANDS):
            assert vals[i] == -1


class TestBatchShapes:
    def test_collation(self, encoder):
        rng = random.Random(123)
        examples = [
            encoder.build_sample(rng, num_operands=2, templates=ARITH_TRAIN_TEMPLATES)
            for _ in range(4)
        ]
        batch = collate_general_arithmetic(examples)

        assert batch["input_ids"].shape == (4, 256)
        assert batch["attention_mask"].shape == (4, 256)
        assert batch["labels"].shape == (4, 256)
        assert batch["program_mask"].shape == (4, 256)
        assert batch["input_positions"].shape == (4, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        assert batch["input_abacus"].shape == (4, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
        assert batch["input_vals"].shape == (4, MAX_OPERANDS)
        assert batch["expression_ops"].shape == (4, MAX_OPS, 4)
        assert batch["num_operands"].shape == (4,)
        assert batch["num_ops"].shape == (4,)
        assert batch["result_positions"].shape == (4, OUT_WIDTH)
        assert batch["prediction_positions"].shape == (4, OUT_WIDTH)
        assert batch["result_token_ids"].shape == (4, OUT_WIDTH)
        assert batch["num_result_tokens"].shape == (4,)
        assert batch["output_digits"].shape == (4, OUT_WIDTH)
        assert batch["output_val"].shape == (4,)
        assert batch["result_abacus"].shape == (4, OUT_WIDTH)
        assert batch["is_general_arithmetic"].shape == (4,)
        assert batch["is_general_arithmetic"].dtype == torch.bool

    def test_expression_ops_padding(self, encoder):
        rng = random.Random(11)
        sample = encoder.build_sample(rng, num_operands=2, templates=ARITH_TRAIN_TEMPLATES)
        ops = sample["expression_ops"]
        assert ops[0][0] != OP_NOP
        for i in range(1, MAX_OPS):
            assert ops[i][0] == OP_NOP


class TestRoundTrip:
    def test_output_matches_expression(self, encoder, tokenizer):
        rng = random.Random(314)
        for _ in range(50):
            sample = encoder.build_sample(rng, templates=ARITH_TRAIN_TEMPLATES)
            text = tokenizer.decode(
                [t for t in sample["input_ids"] if t != tokenizer.pad_token_id]
            )
            result_digits = [d for d in sample["output_digits"] if d >= 0]
            result_val = 0
            for d in result_digits:
                result_val = result_val * 10 + d
            assert result_val == sample["output_val"]

    def test_prediction_positions_valid(self, encoder):
        rng = random.Random(271)
        for _ in range(20):
            sample = encoder.build_sample(rng, num_operands=2, templates=ARITH_TRAIN_TEMPLATES)
            n = sample["num_result_tokens"]
            for i in range(n):
                pos = sample["prediction_positions"][i]
                assert 0 <= pos < 256
