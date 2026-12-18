import random

import pytest

from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, CACHE_ROOT, question_type
from embedded_programs.superclevr.data.generator import FAMILIES, generate

needs_cache = pytest.mark.skipif(not (CACHE_ROOT / "scenes.json").exists(), reason="cache not built")
TYPE_OF_ROOT = {"count": "count", "exist": "exist", "equal_integer": "compare", "less_than": "compare",
                "greater_than": "compare"}


def _type(program):
    root = program[-1].function
    return TYPE_OF_ROOT.get(root, "query" if root.startswith("query_") else "compare")


@needs_cache
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_generated_questions_are_exact_and_in_vocabulary(family):
    from embedded_programs.superclevr.data.dataset import load_scenes
    scenes = load_scenes()[24_000:24_060]
    rng = random.Random(0)
    made = 0
    for scene in scenes:
        row = generate(scene, family, rng)
        if row is None:
            continue
        made += 1
        program = parse(row["program"])
        assert execute(program, scene) == row["answer"]
        assert row["answer"] in ANSWER_INDEX
        assert question_type(row["question"]) == _type(program), row["question"]
        assert row["question"][0].isupper() and row["question"].endswith("?")
    assert made >= 50


@needs_cache
def test_query_questions_never_name_their_answer():
    from embedded_programs.superclevr.data.dataset import load_scenes
    from embedded_programs.superclevr.data.generator import MATERIAL_WORDS, SIZE_WORDS
    scenes = load_scenes()[24_000:24_200]
    rng = random.Random(3)
    words = {**{v: ws for v, ws in SIZE_WORDS.items()}, **{v: ws for v, ws in MATERIAL_WORDS.items()}}
    for family in ("deep_query", "part_query"):
        for scene in scenes:
            row = generate(scene, family, rng)
            if row is None or row["meta"].get("colored"):
                continue                                  # a colored part's attribute is its own
            answer = row["answer"]
            forms = words.get(answer, (answer,))
            # only the target's own description matters: the phrase up to the first "that is"
            text = row["question"].lower().replace("?", " ").split(" that is ")[0]
            if family == "part_query":
                text = text.split(" of the ")[-1]
            for form in forms:
                assert f" {form} " not in f" {text} ", (row["question"], answer)
