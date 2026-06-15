import numpy as np
import pytest

from embedded_programs.compilers.numerical import NumericalProgram


def _simple_product_program():
    p = NumericalProgram()
    p.input("a", "b")
    p.output("c")
    p.known_flag("k_ready", "k_c")
    p.scratch("s_ab")
    p.output_requires("c", "k_c")
    p.product("a", "b", to_scratch="s_ab", to_output=[("c", 1.0)])
    p.flag_implication("k_ready", "k_c")
    return p


class TestPolarizationIdentity:
    def test_product(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 3.0
        x[dm["b"]] = 7.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["c"]] == pytest.approx(21.0, abs=1e-10)

    def test_product_negative(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = -4.0
        x[dm["b"]] = 5.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["c"]] == pytest.approx(-20.0, abs=1e-10)

    def test_product_zero(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 100.0
        x[dm["b"]] = 0.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["c"]] == pytest.approx(0.0, abs=1e-10)


class TestSquare:
    def test_square_positive(self):
        p = NumericalProgram()
        p.input("x")
        p.output("y")
        p.known_flag("k_ready", "k_y")
        p.scratch()
        p.output_requires("y", "k_y")
        p.square("x", to_output=[("y", 1.0)])
        p.flag_implication("k_ready", "k_y")
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["x"]] = 5.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["y"]] == pytest.approx(25.0, abs=1e-10)

    def test_square_negative(self):
        p = NumericalProgram()
        p.input("x")
        p.output("y")
        p.known_flag("k_ready", "k_y")
        p.scratch()
        p.output_requires("y", "k_y")
        p.square("x", to_output=[("y", 1.0)])
        p.flag_implication("k_ready", "k_y")
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["x"]] = -3.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["y"]] == pytest.approx(9.0, abs=1e-10)


class TestLinearRouting:
    def test_weighted_linear(self):
        p = NumericalProgram()
        p.input("a")
        p.output("b")
        p.known_flag("k_ready", "k_b")
        p.scratch()
        p.output_requires("b", "k_b")
        p.linear("a", "b", 2.5)
        p.flag_implication("k_ready", "k_b")
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 4.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["b"]] == pytest.approx(10.0, abs=1e-10)


class TestWriteOnceSemantics:
    def test_scratch_not_overwritten(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 3.0
        x[dm["b"]] = 7.0
        x[dm["k_ready"]] = 1.0
        result, iters = model.forward(x)
        assert result[dm["s_ab"]] == pytest.approx(21.0, abs=1e-10)
        assert iters >= 2


class TestFlagRouting:
    def test_flag_implication(self):
        p = NumericalProgram()
        p.input("x")
        p.output()
        p.known_flag("k_a", "k_b")
        p.scratch()
        p.flag_implication("k_a", "k_b")
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["x"]] = 1.0
        x[dm["k_a"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["k_b"]] > 0.5

    def test_flag_conjunction_both_required(self):
        p = NumericalProgram()
        p.input("x")
        p.output()
        p.known_flag("k_a", "k_b", "k_c")
        p.scratch()
        p.flag_conjunction(["k_a", "k_b"], "k_c")
        model = p.compile()
        dm = model.layout["dim_map"]

        x1 = np.zeros(model.d_model)
        x1[dm["x"]] = 1.0
        x1[dm["k_a"]] = 1.0
        r1, _ = model.forward(x1)
        assert r1[dm["k_c"]] < 0.5

        x2 = np.zeros(model.d_model)
        x2[dm["x"]] = 1.0
        x2[dm["k_a"]] = 1.0
        x2[dm["k_b"]] = 1.0
        r2, _ = model.forward(x2)
        assert r2[dm["k_c"]] > 0.5


class TestInputPreservation:
    def test_inputs_unchanged(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 3.0
        x[dm["b"]] = 7.0
        x[dm["k_ready"]] = 1.0
        result, _ = model.forward(x)
        assert result[dm["a"]] == pytest.approx(3.0)
        assert result[dm["b"]] == pytest.approx(7.0)


class TestConvergence:
    def test_reaches_fixpoint(self):
        p = _simple_product_program()
        model = p.compile()
        dm = model.layout["dim_map"]
        x = np.zeros(model.d_model)
        x[dm["a"]] = 3.0
        x[dm["b"]] = 7.0
        x[dm["k_ready"]] = 1.0
        _, iters = model.forward(x)
        assert iters < model.max_iterations
