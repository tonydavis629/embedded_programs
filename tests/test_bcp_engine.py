from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine
from embedded_programs.data.proofwriter import parse_proofwriter_record, solve_problem
from embedded_programs.data.proofwriter_to_reasoning import pw_to_reasoning
from embedded_programs.data.reasoning import ReasoningProblem


def _make_problem(context, question, answer, depth=1):
    return parse_proofwriter_record({
        "id": "test",
        "context": context,
        "question": question,
        "answer": answer,
        "depth": depth,
    })


def test_unary_chain():
    pw = _make_problem(
        context=(
            "Erin is young. "
            "All white people are young. "
            "All red people are quiet. "
            "Quiet, young people are white. "
            "Young, nice people are red. "
            "If someone is young then they are red."
        ),
        question="Erin is red.",
        answer="True",
    )
    rp = pw_to_reasoning(pw)
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_relational_unknown():
    pw = _make_problem(
        context=(
            "The bald eagle chases the bear. "
            "The bald eagle eats the bear. "
            "The bear chases the bald eagle. "
            "The bear eats the bald eagle. "
            "The bear is green. "
            "The bear is nice. "
            "The bear likes the bald eagle. "
            "If the bear likes the bald eagle and the bald eagle eats the bear then the bald eagle is nice. "
            "If someone is cold and nice then they like the bald eagle."
        ),
        question="The bald eagle does not like the bald eagle.",
        answer="Unknown",
    )
    rp = pw_to_reasoning(pw)
    engine = BCPEngine()
    assert engine.solve(rp) == "Unknown"


def test_ground_rule_fires():
    pw = _make_problem(
        context=(
            "Bob is young. "
            "Bob is big. "
            "If Bob is young and big then Bob is rough."
        ),
        question="Bob is rough.",
        answer="True",
    )
    rp = pw_to_reasoning(pw)
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_negated_query():
    pw = _make_problem(
        context=(
            "Alice is kind. "
            "If someone is kind then they are not rough."
        ),
        question="Alice is not rough.",
        answer="True",
    )
    rp = pw_to_reasoning(pw)
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_empty_problem_returns_unknown():
    pw = _make_problem(
        context="Bob is nice.",
        question="Bob is red.",
        answer="Unknown",
    )
    rp = pw_to_reasoning(pw)
    engine = BCPEngine()
    assert engine.solve(rp) == "Unknown"


def test_xor():
    rp = ReasoningProblem(
        entities=("a",),
        predicates=("P", "Q"),
        variables={("P", ("a",)): 0, ("Q", ("a",)): 1},
        clauses=(
            ((0, True), (1, True)),
            ((0, False), (1, False)),
        ),
        initial_true=frozenset({0}),
        initial_false=frozenset(),
        query_var=1,
        query_var_opposite=-1,
        query_negated=False,
        label="Unknown",
    )
    engine = BCPEngine()
    assert engine.solve(rp) == "Unknown"


def test_unit_propagation():
    rp = ReasoningProblem(
        entities=("a",),
        predicates=("P", "Q"),
        variables={("P", ("a",)): 0, ("Q", ("a",)): 1},
        clauses=(
            ((0, False), (1, True)),
        ),
        initial_true=frozenset({0}),
        initial_false=frozenset(),
        query_var=1,
        query_var_opposite=-1,
        query_negated=False,
        label="True",
    )
    engine = BCPEngine()
    assert engine.solve(rp) == "True"


def test_disjunction_unknown():
    rp = ReasoningProblem(
        entities=("a",),
        predicates=("P", "Q", "R"),
        variables={("P", ("a",)): 0, ("Q", ("a",)): 1, ("R", ("a",)): 2},
        clauses=(
            ((0, True), (1, True)),
            ((1, False), (2, True)),
        ),
        initial_true=frozenset(),
        initial_false=frozenset(),
        query_var=2,
        query_var_opposite=-1,
        query_negated=False,
        label="Unknown",
    )
    engine = BCPEngine()
    assert engine.solve(rp) == "Unknown"


def test_matches_solver_on_proofwriter():
    from embedded_programs.data.proofwriter import load_proofwriter_records
    records = load_proofwriter_records("validation", max_records=200)
    engine = BCPEngine()
    mismatches = []
    for record in records:
        pw = parse_proofwriter_record(record)
        expected = solve_problem(pw)
        rp = pw_to_reasoning(pw)
        got = engine.solve(rp)
        if got != expected:
            mismatches.append((record["id"], expected, got))
    assert not mismatches, f"{len(mismatches)} mismatches: {mismatches[:5]}"
