"""Training argument construction follows calculator annotations without answer shortcuts."""
from fractions import Fraction

from embedded_programs.gsm8k.arguments import argument_target


def test_target_addresses_visible_operands_constants_and_prior_steps():
    result = argument_target([Fraction(48)], ["48/2=24", "48+24=72"], 72)
    assert result["program"] == [["div", 0, 2], ["add", 0, 4]]
    assert "72" not in result["tool_target"]
    assert result["tool_target"].startswith("program = ")


def test_unexplained_or_ambiguous_bindings_are_not_patched_with_answer_values():
    assert argument_target([Fraction(48)], [], 72)["reason"] == "no_checkable_step"
    assert argument_target([Fraction(48)], ["48+7=55"], 55)["reason"] == "unresolved"
    assert argument_target([Fraction(48)], ["48/2=24"], 72)["reason"] == "not_answer"


def test_reference_expression_is_preserved_with_canonical_equal_value_bindings():
    r = argument_target([Fraction(4), Fraction(4)], ["4+4=8", "8*2=16"], 16)
    assert r["program"] == [["add", 0, 0], ["mul", 5, 3]]
    assert r["ambiguous_bindings"] == 2
    # A parenthesized calculation is compiled as written, without answer search.
    r = argument_target([Fraction(30), Fraction(20), Fraction(10)], ["(30+20)/10=5"], 5)
    assert r["program"] == [["add", 0, 1], ["div", 6, 2]]


def test_reference_arithmetic_must_be_correct_and_fit_the_declared_depth():
    assert argument_target([Fraction(3)], ["3*2=7"], 7)["reason"] == "incorrect_calculator_step"
    assert argument_target([Fraction(3)], ["3*2+1=7"], 7, max_ops=1)["reason"] == "too_deep"
    assert argument_target([Fraction(3), Fraction(7)], ["3*2=6", "7=7"], 7)["reason"] == "nonterminal_reference"
