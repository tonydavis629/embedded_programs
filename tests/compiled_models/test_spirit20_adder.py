import torch
import pytest

from embedded_programs.compiled_models.addition.addition_adder import (
    Spirit20Adder,
    _encode_addends,
    _validate_addends,
    add,
    build_model,
    ROPE_PERIOD,
    OMEGA,
    MAX_ADDEND,
    OUTPUT_DIGITS,
    VOCAB_SIZE,
    MODEL_DIM,
)
import math


class TestParameterBudget:
    def test_budget_is_20(self):
        assert Spirit20Adder.parameter_budget() == 20

    def test_actual_params_match_budget(self, spirit20_model):
        total = sum(p.numel() for p in spirit20_model.parameters())
        assert total == 20


class TestEncodeAddends:
    def test_format_length(self):
        seq = _encode_addends(123, 456)
        assert len(seq) == 31

    def test_starts_and_ends_with_zero(self):
        seq = _encode_addends(123, 456)
        assert seq[0] == 0
        assert seq[-1] == 0

    def test_digits_are_lsb_first(self):
        seq = _encode_addends(123, 0)
        a_digits = seq[1:11]
        assert a_digits[0] == 3
        assert a_digits[1] == 2
        assert a_digits[2] == 1

    def test_zero_addends(self):
        seq = _encode_addends(0, 0)
        assert all(d == 0 for d in seq)

    def test_nine_zeros_separate_operands(self):
        seq = _encode_addends(1, 2)
        separator = seq[11:20]
        assert all(d == 0 for d in separator)


class TestValidateAddends:
    def test_rejects_negative(self):
        with pytest.raises(ValueError):
            _validate_addends(-1, 0)

    def test_rejects_overflow(self):
        with pytest.raises(ValueError):
            _validate_addends(10**10, 0)

    def test_rejects_float(self):
        with pytest.raises(ValueError):
            _validate_addends(1.5, 0)

    def test_accepts_max(self):
        _validate_addends(MAX_ADDEND, MAX_ADDEND)

    def test_accepts_zero(self):
        _validate_addends(0, 0)


class TestForwardShape:
    def test_output_shape(self, spirit20_model):
        x = torch.tensor(_encode_addends(0, 0), dtype=torch.long).unsqueeze(0)
        logits = spirit20_model(x)
        assert logits.shape == (1, 31, VOCAB_SIZE)


class TestAddition:
    def test_zero_plus_zero(self, spirit20_model):
        assert add(spirit20_model, 0, 0) == 0

    def test_simple_no_carry(self, spirit20_model):
        assert add(spirit20_model, 1, 2) == 3

    def test_single_carry(self, spirit20_model):
        assert add(spirit20_model, 999, 1) == 1000

    def test_max_addends(self, spirit20_model):
        assert add(spirit20_model, 9999999999, 9999999999) == 19999999998

    def test_commutativity(self, spirit20_model):
        assert add(spirit20_model, 12345, 67890) == add(spirit20_model, 67890, 12345)

    @pytest.mark.parametrize("a,b", [
        (1111111111, 2222222222),
        (5000000000, 5000000000),
        (1234567890, 9876543210),
        (0, 9999999999),
    ])
    def test_correctness_parametric(self, spirit20_model, a, b):
        assert add(spirit20_model, a, b) == a + b


class TestModelComponents:
    def test_rope_period(self):
        assert ROPE_PERIOD == 19.0
        assert OMEGA == pytest.approx(2 * math.pi / 19.0)

    def test_quad_embedding_shape(self, spirit20_model):
        w = spirit20_model.embed_tokens.weight()
        assert w.shape == (VOCAB_SIZE, MODEL_DIM)

    def test_randomized_copy_differs(self, spirit20_model):
        clone = spirit20_model.randomized_copy(seed=42)
        for p_orig, p_clone in zip(spirit20_model.parameters(), clone.parameters()):
            assert not torch.equal(p_orig, p_clone)

    def test_build_model_returns_pair(self):
        model, metadata = build_model()
        assert isinstance(model, Spirit20Adder)
        assert metadata["params"] == 20
