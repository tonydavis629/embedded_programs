"""The program head trained from answers alone: the answer gradient must reach the skeleton and slot
logits through the mixture over candidate programs executed on a per-image scene with part laws, and
the saved run must load through the one program-head loader."""
import json
import random

import pytest
import torch

from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import load_inventory
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief, one_hot_scene
from embedded_programs.superclevr.data.dataset import CACHE_ROOT, load_questions, load_scenes
from embedded_programs.superclevr.reader.heads import ProgramHead, load_program_head, save_program_head
from embedded_programs.superclevr.reader.reader import ProgramBelief
from embedded_programs.superclevr.reader.training import answer_objective

pytestmark = pytest.mark.skipif(not (CACHE_ROOT / "questions_val_parts.json").exists(), reason="Super-CLEVR cache absent")
H = 64


def _rows(n=4):
    rows = random.Random(3).sample(load_questions("val_parts"), n)
    programs = {int(k): v for k, v in json.loads((CACHE_ROOT / "gold_programs_val_parts.json").read_text()).items()}
    return rows, {r["question_index"]: programs[r["question_index"]] for r in rows}


def test_answer_gradient_reaches_skeleton_and_slots_and_the_nll_falls():
    inventory = load_inventory()
    part_space = default_part_space(DEFAULT_SPACE)
    rows, _ = _rows()
    scenes = load_scenes()
    beliefs = [one_hot_scene(scenes[r["image_index"]], 10, part_space=part_space) for r in rows]
    scene = SceneBelief(*(torch.cat([getattr(b, f) for b in beliefs]) for f in ("presence", "attrs", "rel", "parts")))
    torch.manual_seed(0)
    head = ProgramHead(n_skeletons=len(inventory.skeletons), hidden=H, dim=32, n_layers=1)
    hidden, mask = torch.randn(4, 9, H), torch.ones(4, 9)
    gold = torch.tensor([r["answer_index"] for r in rows])
    rows_index = torch.arange(4)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)

    def step():
        skel, slots = head(hidden, mask)
        belief = ProgramBelief(skel.log_softmax(-1), slots.log_softmax(-1))
        loss, info = answer_objective(inventory, scene, belief, gold, k=4, cover=111, cover_min=0.001, explore=0,
                                      entropy_weight=0.0, rows=rows_index, part_space=part_space, nll_floor=0.001)
        optimizer.zero_grad()
        loss.backward()
        return loss, info

    loss, info = step()
    assert head.skeleton.weight.grad.abs().sum() > 0 and head.slot_out.grad.abs().sum() > 0
    assert info["candidates"] > 100                                   # every skeleton receives credit early
    first = info["answer_nll"]
    for _ in range(30):
        optimizer.step()
        loss, info = step()
    assert info["answer_nll"] < first - 0.5


def test_saved_run_loads_through_the_program_head_loader(tmp_path):
    inventory = load_inventory()
    head = ProgramHead(n_skeletons=len(inventory.skeletons), dim=32, n_layers=1)
    cfg = {"model_path": "/nowhere", "read_layer": 12, "dim": 32, "n_layers": 1}
    save_program_head(tmp_path / "run", head, cfg, inventory)
    loaded, loaded_cfg = load_program_head(tmp_path / "run", inventory, "cpu")
    assert loaded_cfg == cfg and torch.equal(loaded.skeleton.weight, head.skeleton.weight)
    other = load_inventory()
    other.keys[0] = "scene count scene count"
    with pytest.raises(AssertionError):
        load_program_head(tmp_path / "run", other, "cpu")
