import itertools
import random

import pytest
import torch

from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.programs import attribute_matches, parse
from embedded_programs.superclevr.data.dataset import (
    ANSWER_VOCAB, CACHE_ROOT, FINE_SHAPES, SHAPE_CATEGORIES, answer_index, format_answer)

needs_cache = pytest.mark.skipif(not (CACHE_ROOT / "inventory.json").exists(),
                                 reason="Super-CLEVR cache not built")


@pytest.fixture(scope="module")
def cache():
    from embedded_programs.superclevr.program.program_inventory import load_inventory
    from embedded_programs.superclevr.data.dataset import load_gold_programs, load_questions, load_scenes
    return {"scenes": load_scenes(), "inventory": load_inventory(),
            "val": load_questions("val"), "val_programs": load_gold_programs("val"),
            "train": load_questions("train"), "train_programs": load_gold_programs("train")}


def test_shape_hierarchy_and_display_names():
    assert sorted(FINE_SHAPES) == sorted(itertools.chain(*SHAPE_CATEGORIES.values()))
    assert attribute_matches("shape", "car", "sedan") and not attribute_matches("shape", "car", "jet")
    assert attribute_matches("shape", "sedan", "sedan") and not attribute_matches("shape", "suv", "sedan")
    assert attribute_matches("color", "red", "red") and not attribute_matches("color", "red", "blue")
    assert format_answer("utility") == "utility bike" and format_answer("jet") == "jet"
    assert format_answer(True) == "yes" and format_answer(False) == "no" and format_answer(3) == "3"


def test_answer_vocab_round_trip():
    assert len(ANSWER_VOCAB) == 46 == len(set(ANSWER_VOCAB))
    assert all(ANSWER_VOCAB[answer_index(answer)] == answer for answer in ANSWER_VOCAB)
    assert answer_index("utility") == answer_index("utility bike")
    assert answer_index(True) == answer_index("yes") and answer_index(0) == answer_index("0")


@needs_cache
def test_executor_matches_gold_on_real_questions(cache):
    rows = random.Random(0).sample(cache["val"], 2_000)
    for row in rows:
        program = parse(cache["val_programs"][row["question_index"]])
        assert execute(program, cache["scenes"][row["image_index"]]) == row["answer"], row["question_index"]


@needs_cache
def test_inventory_covers_all_skeletons_and_round_trips(cache):
    inventory = cache["inventory"]
    assert len(inventory.skeletons) == 111                     # 78 original + 33 part and deep-chain skeletons
    rows = random.Random(1).sample(cache["train"], 20_000)
    for row in rows:
        program = parse(cache["train_programs"][row["question_index"]])
        skeleton_id, slots = inventory.encode(program)
        rebuilt = inventory.materialize(skeleton_id, slots)
        assert inventory.encode(rebuilt) == (skeleton_id, slots)
        assert execute(rebuilt, cache["scenes"][row["image_index"]]) == row["answer"]


def test_top_k_assignments_equal_brute_force():
    from embedded_programs.superclevr.program.program_inventory import top_k_assignments
    g = torch.Generator().manual_seed(0)
    n_skel, n_slots, n_values, k = 3, 4, 3, 5
    skel_logp = torch.log_softmax(torch.randn(2, n_skel, generator=g), -1)
    slot_logp = torch.log_softmax(torch.randn(2, n_slots, n_values, generator=g), -1)
    used = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 1], [1, 1, 1, 1]], dtype=torch.bool)
    skel_ids, slot_ids, logp = top_k_assignments(skel_logp, slot_logp, used, k)
    for b in range(2):
        joint = {}
        for s in range(n_skel):
            free = [i for i in range(n_slots) if used[s, i]]
            for values in itertools.product(range(n_values), repeat=len(free)):
                slots = [0] * n_slots
                for i, v in zip(free, values):
                    slots[i] = v
                joint[(s, tuple(slots))] = skel_logp[b, s] + sum(slot_logp[b, i, v] for i, v in zip(free, values))
        best = sorted(joint.values(), reverse=True)[:k]
        assert torch.allclose(logp[b], torch.stack(best), atol=1e-6)
        for i in range(k):
            key = (int(skel_ids[b, i]), tuple(int(v) for v in slot_ids[b, i]))
            assert torch.allclose(joint[key], logp[b, i], atol=1e-6)


@needs_cache
def test_question_type_from_text_matches_program_root(cache):
    from embedded_programs.superclevr.data.dataset import question_type
    for row in cache["val"]:
        root = cache["val_programs"][row["question_index"]][-1].split("=")[0]
        kind = root if root in ("count", "exist") else "query" if root.startswith("query_") else "compare"
        assert question_type(row["question"]) == kind, row["question"]
