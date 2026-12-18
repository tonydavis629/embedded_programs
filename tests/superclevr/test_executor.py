import random

from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.programs import normalize_program


def test_executor_matches_2000_val_questions(val_questions, val_scenes):
    questions = random.Random(0).sample(val_questions, 2_000)
    for question in questions:
        actual = execute(normalize_program(question["program"]), val_scenes[question["image_index"]])
        assert actual == question["answer"], question["question_index"]

