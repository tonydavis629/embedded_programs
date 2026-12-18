"""A listing built from the reference scene, run through the listing path and the exact executor,
must reproduce the stored answers: it is the analysis row that bounds the listing's share of the error."""
import json
import random

import pytest
import torch

from embedded_programs.superclevr.program.belief_executor import execute_belief, execute_programs
from embedded_programs.superclevr.program.part_belief import default_part_space, one_hot_parts
from embedded_programs.superclevr.program.program_inventory import load_inventory
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief
from embedded_programs.superclevr.data.dataset import CACHE_ROOT, load_questions, load_scenes
from embedded_programs.superclevr.reader.listing_belief import listing_belief, listing_boxes, reference_listing

pytestmark = pytest.mark.skipif(not (CACHE_ROOT / "questions_test_big.json").exists(), reason="Super-CLEVR cache absent")


def test_reference_listing_reproduces_stored_answers_through_the_listing_path():
    scenes = load_scenes()
    rows = random.Random(0).sample(load_questions("test_big"), 300)
    programs = {int(k): v for k, v in json.loads((CACHE_ROOT / "gold_programs_test_big.json").read_text()).items()}
    inventory = load_inventory()
    part_space = default_part_space(DEFAULT_SPACE)
    hits = 0
    for r in rows:
        scene = scenes[r["image_index"]]
        belief = listing_belief(reference_listing(scene))
        belief = SceneBelief(belief.presence, belief.attrs, belief.rel, one_hot_parts(scene, 10, part_space))
        skel, slots = inventory.encode(parse(programs[r["question_index"]]))
        law = execute_programs(inventory.skeletons, torch.tensor([skel]), torch.tensor([slots]), belief.state(),
                               belief.rel, DEFAULT_SPACE, execute_belief, belief.parts, part_space)
        hits += int(law.mass[0].argmax()) == r["answer_index"] and float(law.mass[0].sum()) > 0.99
    assert hits == 300


def test_reference_listing_boxes_are_the_mask_boxes_in_native_pixels():
    scene = load_scenes()[27000]
    listing = reference_listing(scene)
    boxes = listing_boxes(listing)
    x, y, w, h = scene["objects"][0]["bbox"]
    assert boxes[0].tolist() == [x, y, x + w, y + h]
    assert boxes[len(scene["objects"])].tolist() == [0, 0, 0, 0]
    assert listing["objects"][0]["centre"] == [x + w / 2, y + h / 2]
