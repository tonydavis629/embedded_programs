#!/usr/bin/env python
"""Build the Super-CLEVR cache and check gate G0.

Writes, under ``output_dir``: compact scenes, model-visible question rows per split (answer is
the only label), gold programs per split in separate files (analysis and reference arms only),
the train-only skeleton inventory, scene tensors for the reference arm and diagnostics, and
the ``val1k`` / ``test5k`` evaluation subsets.

G0: ``executor.py`` (with the shape hierarchy and display names) reproduces every stored answer
of every kept question, and the train inventory covers val and test.

    uv run python scripts/data/superclevr/build_cache.py configs/superclevr/data/scene_cache.yaml
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.data.questions import stratified_sample  # noqa: E402
from embedded_programs.superclevr.program.executor import execute  # noqa: E402
from embedded_programs.superclevr.program.program_inventory import inventory_from_cache  # noqa: E402
from embedded_programs.superclevr.program.programs import (  # noqa: E402
    RELATIONS, ProgramError, linearize, normalize_program, validate)
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE  # noqa: E402
from embedded_programs.superclevr.data.dataset import (  # noqa: E402
    IMAGE_SIZE, MAX_OBJECTS, compact_scene, is_junk, load_raw_questions, load_raw_scenes,
    question_row)
from embedded_programs.config.cli import load_cli_config  # noqa: E402


def scene_tensors(scenes: list[dict]) -> dict:
    """Gold scenes as tensors (reference arm and answer-free diagnostics only)."""
    n = len(scenes)
    combo = torch.full((n, MAX_OBJECTS), -1, dtype=torch.long)
    centre = torch.zeros(n, MAX_OBJECTS, 2)
    relation = torch.zeros(n, MAX_OBJECTS, MAX_OBJECTS, len(RELATIONS), dtype=torch.bool)
    for i, scene in enumerate(scenes):
        for k, obj in enumerate(scene["objects"]):
            combo[i, k] = DEFAULT_SPACE.combo_index(obj)
            centre[i, k] = torch.tensor(obj["pixel"], dtype=torch.float) / torch.tensor(IMAGE_SIZE)
        for r, name in enumerate(RELATIONS):
            for j, targets in enumerate(scene["relationships"][name]):
                relation[i, j, targets, r] = True
    return {"combo": combo, "n_objects": (combo >= 0).sum(1), "centre": centre, "relation": relation}


def main() -> None:
    cfg = load_cli_config(description=__doc__)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenes = [compact_scene(s) for s in load_raw_scenes()]
    assert [s["image_index"] for s in scenes] == list(range(len(scenes)))
    (out / "scenes.json").write_text(json.dumps(scenes))
    torch.save(scene_tensors(scenes), out / "scene_tensors.pt")
    print(f"scenes {len(scenes)}", flush=True)

    rows = {name: [] for name in cfg.splits}
    programs = {name: {} for name in cfg.splits}
    dropped = Counter()
    for q in load_raw_questions():
        if is_junk(q):
            dropped["junk_shape"] += 1
            continue
        program = normalize_program(q["program"])
        try:
            validate(program)
        except ProgramError:
            dropped["malformed_program"] += 1
            continue
        split = next(name for name, (lo, hi) in cfg.splits.items() if lo <= q["image_index"] < hi)
        row = question_row(q)
        # G0: the discrete executor reproduces every stored answer
        assert execute(program, scenes[q["image_index"]]) == row["answer"], q["question_index"]
        rows[split].append(row)
        programs[split][row["question_index"]] = list(linearize(program))
    print("G0 PASS: executor reproduces all kept answers;", dict(dropped),
          {k: len(v) for k, v in rows.items()}, flush=True)

    for split in cfg.splits:
        (out / f"gold_programs_{split}.json").write_text(json.dumps(programs[split]))
    inventory = inventory_from_cache(out)          # train-only skeletons; asserts val/test coverage
    print(f"inventory: {len(inventory.skeletons)} skeletons from train")
    for split in cfg.splits:
        (out / f"questions_{split}.json").write_text(json.dumps(rows[split]))
    val1k = stratified_sample(rows["val"], cfg.val1k_size, cfg.seed)
    (out / "questions_val1k.json").write_text(json.dumps(val1k))
    lo, hi = cfg.splits["test"]
    images = set(random.Random(cfg.seed).sample(range(lo, hi), cfg.test5k_images))
    test5k = [r for r in rows["test"] if r["image_index"] in images]
    (out / "questions_test5k.json").write_text(json.dumps(test5k))
    (out / "build_config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    print(f"val1k {len(val1k)}  test5k {len(test5k)}  "
          f"templates test5k {dict(Counter(r['template'] for r in test5k))}")


if __name__ == "__main__":
    main()
