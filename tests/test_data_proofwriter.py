from embedded_programs.data.proofwriter import parse_atom, parse_proofwriter_record, parse_rule, solve_problem


def test_parse_unary_and_binary_atoms():
    unary = parse_atom("Gary is not smart.")
    binary = parse_atom("The bear likes the bald eagle.")

    assert unary.subject == "gary"
    assert unary.relation == "smart"
    assert unary.negated is True
    assert unary.obj is None

    assert binary.subject == "the bear"
    assert binary.relation == "like"
    assert binary.obj == "the bald eagle"
    assert binary.negated is False


def test_parse_if_rule_with_binary_atoms():
    rule = parse_rule(
        "If the bear likes the bald eagle and the bald eagle eats the bear then the bald eagle is nice."
    )

    assert len(rule.antecedents) == 2
    assert rule.antecedents[0].relation == "like"
    assert rule.antecedents[1].relation == "eat"
    assert rule.consequent.relation == "nice"
    assert rule.consequent.subject == "the bald eagle"


def test_parse_generic_rule():
    rule = parse_rule("Young, round people are white.")

    assert len(rule.antecedents) == 2
    assert {atom.relation for atom in rule.antecedents} == {"young", "round"}
    assert rule.consequent.relation == "white"


def test_symbolic_solver_unary_case():
    record = {
        "id": "sample-unary",
        "context": (
            "Erin is young. "
            "All white people are young. "
            "All red people are quiet. "
            "Quiet, young people are white. "
            "Young, nice people are red. "
            "If someone is young then they are red."
        ),
        "question": "Erin is red.",
        "answer": "True",
        "depth": 1,
    }

    problem = parse_proofwriter_record(record)

    assert solve_problem(problem) == "True"


def test_symbolic_solver_relational_unknown_case():
    record = {
        "id": "sample-rel",
        "context": (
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
        "question": "The bald eagle does not like the bald eagle.",
        "answer": "Unknown",
        "depth": 1,
    }

    problem = parse_proofwriter_record(record)

    assert solve_problem(problem) == "Unknown"
