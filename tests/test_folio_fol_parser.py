from embedded_programs.data.folio_fol_parser import (
    folio_to_reasoning,
    parse_fol,
    Pred,
    Not,
    And,
    Implies,
    ForAll,
    Exists,
    Xor,
)
from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine


def test_parse_simple_predicate():
    expr = parse_fol("Happy(alice)")
    assert isinstance(expr, Pred)
    assert expr.name == "Happy"
    assert expr.args == ("alice",)


def test_parse_implication():
    expr = parse_fol("P(x) → Q(x)")
    assert isinstance(expr, Implies)


def test_parse_forall():
    expr = parse_fol("∀x (P(x) → Q(x))")
    assert isinstance(expr, ForAll)
    assert expr.var == "x"
    assert isinstance(expr.body, Implies)


def test_parse_exists():
    expr = parse_fol("∃x P(x)")
    assert isinstance(expr, Exists)
    assert isinstance(expr.body, Pred)


def test_parse_xor():
    expr = parse_fol("P(x) ⊕ Q(x)")
    assert isinstance(expr, Xor)


def test_parse_negation():
    expr = parse_fol("¬P(x)")
    assert isinstance(expr, Not)
    assert isinstance(expr.child, Pred)


def test_parse_conjunction():
    expr = parse_fol("P(x) ∧ Q(x)")
    assert isinstance(expr, And)
    assert len(expr.children) == 2


def test_parse_multi_arity():
    expr = parse_fol("Likes(alice, bob)")
    assert isinstance(expr, Pred)
    assert expr.args == ("alice", "bob")


def test_parse_complex_formula():
    expr = parse_fol("∀x (InClub(x) ∧ Performs(x) → Attends(x))")
    assert isinstance(expr, ForAll)


def test_graceful_none_on_malformed():
    result = folio_to_reasoning({"metadata": {"premises_fol": None, "conclusion_fol": None}})
    assert result is None


def test_graceful_none_on_empty():
    result = folio_to_reasoning({"metadata": {}})
    assert result is None


def test_simple_folio_round_trip():
    record = {
        "answer": "True",
        "metadata": {
            "premises_fol": "Smart(alice)\n∀x (Smart(x) → Happy(x))",
            "conclusion_fol": "Happy(alice)",
        },
    }
    rp = folio_to_reasoning(record)
    assert rp is not None
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_folio_negated_conclusion():
    record = {
        "answer": "False",
        "metadata": {
            "premises_fol": "Tall(bob)\n∀x (Tall(x) → Strong(x))",
            "conclusion_fol": "¬Strong(bob)",
        },
    }
    rp = folio_to_reasoning(record)
    assert rp is not None
    engine = BCPEngine()
    assert engine.solve(rp) == "False"


def test_folio_unknown():
    record = {
        "answer": "Unknown",
        "metadata": {
            "premises_fol": "Smart(alice)",
            "conclusion_fol": "Tall(alice)",
        },
    }
    rp = folio_to_reasoning(record)
    assert rp is not None
    engine = BCPEngine()
    assert engine.solve(rp) == "Unknown"


def test_folio_conjunction_antecedent():
    record = {
        "answer": "True",
        "metadata": {
            "premises_fol": "A(c) ∧ B(c)\n∀x (A(x) ∧ B(x) → C(x))",
            "conclusion_fol": "C(c)",
        },
    }
    rp = folio_to_reasoning(record)
    assert rp is not None
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_folio_parse_on_real_data():
    from embedded_programs.data.nli import load_nli_records
    records = load_nli_records("validation", datasets=["folio"], max_records=50)
    engine = BCPEngine()
    parsed = 0
    correct = 0
    for record in records:
        rp = folio_to_reasoning(record)
        if rp is None:
            continue
        parsed += 1
        result = engine.solve(rp)
        if result == record["answer"]:
            correct += 1
    assert parsed > 0, "Should parse at least some FOLIO records"
    print(f"Parsed {parsed}/{len(records)}, correct {correct}/{parsed}")
