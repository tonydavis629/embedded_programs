import pytest

from embedded_programs.superclevr.program.programs import (
    ProgramError,
    linearize,
    normalize_program,
    parse,
    validate,
)


def test_program_round_trip_across_real_families(val_questions):
    for question in val_questions[::1499]:
        program = normalize_program(question["program"])
        assert parse(linearize(program)) == program
        assert validate(program) in {"Int", "Bool", "Attr"}


def test_normalizes_closure_field_aliases():
    raw = [
        {"type": "scene", "inputs": [], "side_inputs": []},
        {"type": "filter_color", "inputs": [0], "side_inputs": ["red"]},
        {"type": "count", "inputs": [1], "side_inputs": []},
    ]
    program = normalize_program(raw)
    assert linearize(program) == ("scene", "filter_color=red", "count")
    assert parse(linearize(program)) == program


def test_validation_rejects_wrong_types():
    raw = [
        {"function": "scene", "inputs": [], "value_inputs": []},
        {"function": "count", "inputs": [0], "value_inputs": []},
        {"function": "unique", "inputs": [1], "value_inputs": []},
    ]
    with pytest.raises(ProgramError, match="input type"):
        validate(normalize_program(raw))

