from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.data.proofwriter import parse_proofwriter_record, solve_problem


def _make_problem(context, question, answer, depth=1):
    return parse_proofwriter_record({
        "id": "test",
        "context": context,
        "question": question,
        "answer": answer,
        "depth": depth,
    })


def test_unary_chain():
    problem = _make_problem(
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
    engine = HornClauseEngine()
    assert engine.solve(problem) == "True"


def test_relational_unknown():
    problem = _make_problem(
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
    engine = HornClauseEngine()
    assert engine.solve(problem) == "Unknown"


def test_ground_rule_fires():
    problem = _make_problem(
        context=(
            "Bob is young. "
            "Bob is big. "
            "If Bob is young and big then Bob is rough."
        ),
        question="Bob is rough.",
        answer="True",
    )
    engine = HornClauseEngine()
    assert engine.solve(problem) == "True"


def test_negated_query():
    problem = _make_problem(
        context=(
            "Alice is kind. "
            "If someone is kind then they are not rough."
        ),
        question="Alice is not rough.",
        answer="True",
    )
    engine = HornClauseEngine()
    assert engine.solve(problem) == "True"


def test_empty_problem_returns_unknown():
    problem = _make_problem(
        context="Bob is nice.",
        question="Bob is red.",
        answer="Unknown",
    )
    engine = HornClauseEngine()
    assert engine.solve(problem) == "Unknown"


def test_matches_solver_on_sample():
    from embedded_programs.data.proofwriter import load_proofwriter_records
    records = load_proofwriter_records("validation", max_records=200)
    engine = HornClauseEngine()
    mismatches = []
    for record in records:
        problem = parse_proofwriter_record(record)
        expected = solve_problem(problem)
        got = engine.solve(problem)
        if got != expected:
            mismatches.append((record["id"], expected, got))
    assert not mismatches, f"{len(mismatches)} mismatches: {mismatches[:5]}"
