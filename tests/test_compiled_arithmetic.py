import random

import numpy as np
import pytest

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    ArithmeticExpressionCompiler,
    BinOp,
    Num,
    ast_to_string,
    collect_leaves,
    compile_and_run,
    evaluate_ast,
    generate_expression,
    ground_truth,
    parse,
)
from embedded_programs.compilers.numerical import NumericalProgram


class TestParser:
    def test_simple_add(self):
        ast = parse("3 + 5")
        assert isinstance(ast, BinOp)
        assert ast.op == "+"
        assert ast.left.value == 3
        assert ast.right.value == 5

    def test_pemdas_mul_before_add(self):
        ast = parse("2 + 3 * 4")
        assert ast.op == "+"
        assert ast.left.value == 2
        assert ast.right.op == "*"

    def test_pemdas_parens(self):
        ast = parse("(2 + 3) * 4")
        assert ast.op == "*"
        assert ast.left.op == "+"

    def test_left_associativity(self):
        ast = parse("10 - 3 - 2")
        assert ast.op == "-"
        assert ast.left.op == "-"
        assert ast.left.left.value == 10
        assert ast.left.right.value == 3
        assert ast.right.value == 2

    def test_div_before_add(self):
        ast = parse("10 + 6 / 3")
        assert ast.op == "+"
        assert ast.right.op == "/"

    def test_complex_expression(self):
        ast = parse("2 * 3 + 4 * 5")
        result = evaluate_ast(ast)
        assert result == 26.0


class TestIndividualOps:
    def test_add(self):
        assert compile_and_run(parse("3 + 5")) == 8

    def test_sub(self):
        assert compile_and_run(parse("10 - 3")) == 7

    def test_mul(self):
        assert compile_and_run(parse("4 * 7")) == 28

    def test_div(self):
        assert compile_and_run(parse("24 / 6")) == 4

    def test_add_zero(self):
        assert compile_and_run(parse("0 + 0")) == 0

    def test_mul_zero(self):
        assert compile_and_run(BinOp("*", Num(5), Num(0))) == 0

    def test_div_exact(self):
        assert compile_and_run(parse("81 / 9")) == 9

    def test_sub_to_zero(self):
        assert compile_and_run(parse("42 - 42")) == 0


class TestMultiLevel:
    def test_add_mul(self):
        assert compile_and_run(parse("3 + 4 * 5")) == 23

    def test_paren_mul(self):
        assert compile_and_run(parse("(3 + 4) * 5")) == 35

    def test_two_products(self):
        ast = parse("2 * 3 + 4 * 5")
        assert compile_and_run(ast) == 26

    def test_sub_product(self):
        ast = parse("2 * 3 + 4 * 5 - 6")
        assert compile_and_run(ast) == 20

    def test_nested_parens(self):
        ast = parse("(2 + 3) * (7 - 4)")
        assert compile_and_run(ast) == 15


class TestDivisionChains:
    def test_div_add(self):
        ast = parse("24 / 6 + 3")
        assert compile_and_run(ast) == 7

    def test_mul_div(self):
        ast = parse("6 * 7 / 3")
        assert compile_and_run(ast) == 14

    def test_paren_div_mul(self):
        ast = BinOp("*", BinOp("/", BinOp("+", Num(10), Num(20)), Num(5)), Num(3))
        assert compile_and_run(ast) == 18

    def test_double_div(self):
        ast = parse("72 / 8 / 3")
        assert compile_and_run(ast) == 3


class TestSingleOperand:
    def test_single_num(self):
        ast = Num(42)
        compiler = ArithmeticExpressionCompiler(ast)
        assert len(compiler.leaves) == 1


class TestEdgeCases:
    def test_operand_zero(self):
        ast = BinOp("+", Num(0), Num(5))
        assert compile_and_run(ast) == 5

    def test_result_zero(self):
        ast = BinOp("-", Num(7), Num(7))
        assert compile_and_run(ast) == 0

    def test_large_operands(self):
        ast = BinOp("+", Num(99), Num(99))
        assert compile_and_run(ast) == 198


class TestExpressionGenerator:
    def test_generates_valid(self):
        rng = random.Random(123)
        for _ in range(100):
            ast, result = generate_expression(rng, num_operands=2)
            assert result >= 0
            assert result < 10 ** 7

    def test_various_operand_counts(self):
        rng = random.Random(456)
        for n in [2, 3, 4, 5, 10]:
            ast, result = generate_expression(rng, num_operands=n)
            assert result >= 0
            assert result < 10 ** 7


class TestPWLReciprocalSeed:
    def test_reciprocal_accuracy(self):
        p = NumericalProgram()
        p.input("x")
        p.output("y")
        p.known_flag("k_trigger", "k_y")
        p.output_requires("y", "k_y")
        p.reciprocal_seed("x", "y", lo=1.0, hi=100.0, n_segments=16)
        p.flag_implication("k_trigger", "k_y")

        compiled = p.compile(max_iterations=5)
        dm = compiled.layout["dim_map"]

        for val in [2.0, 5.0, 10.0, 50.0, 99.0]:
            x = np.zeros(compiled.d_model)
            x[dm["x"]] = val
            x[dm["k_trigger"]] = 1.0
            state, _ = compiled.forward(x)
            approx = state[dm["y"]]
            exact = 1.0 / val
            rel_error = abs(approx - exact) / exact
            assert rel_error < 0.15, f"PWL 1/{val}: approx={approx:.6f} exact={exact:.6f} error={rel_error:.4f}"

    def test_reciprocal_via_division(self):
        for divisor in [2, 3, 4, 5, 6, 7, 8, 9]:
            dividend = divisor * 7
            ast = BinOp("/", Num(dividend), Num(divisor))
            assert compile_and_run(ast) == 7


class TestBruteForce:
    def test_10000_random_expressions(self):
        rng = random.Random(2026)
        correct = 0
        total = 10000
        for _ in range(total):
            ast, expected = generate_expression(rng)
            got = compile_and_run(ast)
            if got == expected:
                correct += 1
        assert correct == total, f"Only {correct}/{total} correct"
