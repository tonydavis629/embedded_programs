import numpy as np
import pytest

from embedded_programs.compilers.rasp import RASPCompiler


@pytest.fixture
def reverse_model():
    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    rev = c.map(indices, lambda i, n: n - 1 - i)
    sel = c.select(keys=indices, queries=rev)
    c.aggregate(sel, tokens)
    return c.compile()


@pytest.fixture
def shift_model():
    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    shifted = c.map(indices, lambda i, n: (i - 1) % n)
    sel = c.select(keys=indices, queries=shifted)
    c.aggregate(sel, tokens)
    return c.compile()


@pytest.fixture
def broadcast_model():
    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    target = c.constant(2)
    sel = c.select(keys=indices, queries=target)
    c.aggregate(sel, tokens)
    return c.compile()


class TestReverseProgram:
    def test_reverses_sequence(self, reverse_model):
        result = reverse_model.run(np.array([3, 1, 4, 1, 5, 9]))
        np.testing.assert_array_equal(result, [9, 5, 1, 4, 1, 3])

    def test_all_same_tokens(self, reverse_model):
        result = reverse_model.run(np.array([7, 7, 7, 7, 7, 7]))
        np.testing.assert_array_equal(result, [7, 7, 7, 7, 7, 7])

    def test_double_reverse_is_identity(self, reverse_model):
        original = np.array([0, 1, 2, 3, 4, 5])
        first = reverse_model.run(original)
        X = reverse_model.encode(first)
        X, _ = reverse_model.forward(X)
        second = reverse_model.decode(X)
        np.testing.assert_array_equal(second, original)


class TestRightShiftProgram:
    def test_circular_shift(self, shift_model):
        result = shift_model.run(np.array([1, 2, 3, 4, 5, 6]))
        np.testing.assert_array_equal(result, [6, 1, 2, 3, 4, 5])


class TestBroadcastProgram:
    def test_broadcasts_position_2(self, broadcast_model):
        result = broadcast_model.run(np.array([3, 1, 4, 1, 5, 9]))
        np.testing.assert_array_equal(result, [4, 4, 4, 4, 4, 4])


class TestModelStructure:
    def test_dimensions_no_bias(self, reverse_model):
        assert reverse_model.d_model == 10 + 6 + 10

    def test_dimensions_with_bias(self, broadcast_model):
        assert broadcast_model.d_model == 10 + 6 + 10 + 1
        assert broadcast_model.has_bias is True

    def test_encode_one_hot(self, reverse_model):
        X = reverse_model.encode(np.array([3, 1, 4]))
        assert X[0, 3] == 1.0
        assert X[0, 10 + 0] == 1.0
        assert X[1, 1] == 1.0
        assert X[1, 10 + 1] == 1.0
        assert X[2, 4] == 1.0
        assert X[2, 10 + 2] == 1.0

    def test_attention_is_near_hard(self, reverse_model):
        X = reverse_model.encode(np.array([3, 1, 4, 1, 5, 9]))
        _, attentions = reverse_model.forward(X)
        for attn in attentions:
            assert attn.max() > 0.99

    def test_sparse_weights(self, reverse_model):
        total, nonzero = reverse_model.param_summary()
        assert nonzero < total
        assert nonzero / total < 0.2
