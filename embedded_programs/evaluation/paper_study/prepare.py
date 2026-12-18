"""Offline source auditing for the shared paper manifests; annotations stay here."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_jsonl, write_task


def prepare_clutrr(root, cfg):
    from embedded_programs.clutrr.data import load_task

    data_root = Path(cfg["root"])
    splits = {}
    for split, rows in load_task(cfg["task"], data_root).items():
        splits[split] = [{
            "id": r.id,
            "input": {"story": r.story, "query": list(r.query),
                      "edge_pairs": [list(p) for p in r.edge_pairs], "edge_sentences": list(r.edge_sentences)},
            "metadata": {"group": r.id, "length": r.length}, "answer": r.target,
            "arguments": {"tool_target": "edges = " + json.dumps([
                [*pair, relation] for pair, relation in zip(r.edge_pairs, r.edge_relations)]),
                          "edge_relations": list(r.edge_relations), "source": "CLUTRR training edge_types"},
        } for r in rows]
    assert len(splits["train"]) == 12064
    # Exact repeated public examples occur in the supplied splits under different IDs.
    # Preserve all test rows and remove contamination from the training/selection pools.
    original_counts = {s: len(rows) for s, rows in splits.items()}
    test_inputs = {digest(r["input"]) for r in splits["test"]}
    splits["validation"] = [r for r in splits["validation"] if digest(r["input"]) not in test_inputs]
    excluded = test_inputs | {digest(r["input"]) for r in splits["validation"]}
    splits["train"] = [r for r in splits["train"] if digest(r["input"]) not in excluded]
    for rows in splits.values():
        for row in rows:
            row["metadata"]["group"] = "clutrr:" + digest(row["input"])[:24]
    return write_task(root, "clutrr", splits, {"config": cfg,
        "original_counts": original_counts,
        "removed_overlapping_rows": {s: original_counts[s] - len(rows) for s, rows in splits.items()},
        "sources": {
        split: file_digest(data_root / cfg["task"] / f"{split}.csv") for split in splits}})


def prepare_gsm8k(root, cfg):
    """Recover authentic originals by exact source-question identity, never group names."""
    source = json.loads(Path(cfg["source"]).read_text())
    originals = {r["question"]: r for r in source}
    raw = read_jsonl(cfg["historical_train"])
    train = [r for r in raw if r["question"] in originals]
    assert len(train) == len({r["question"] for r in train}) == 7025
    pools = {"train": train, "validation": read_jsonl(cfg["development"]),
             "test": read_jsonl(cfg["test"])}
    splits = {}
    for split, rows in pools.items():
        out = []
        for r in rows:
            q = r["question"]
            row_id = "gsm8k:" + digest(q)[:24]
            arguments = {}
            if split == "train":
                # Parse argument supervision later with a tested canonical tool serializer.
                # Do not mistake the answer-derived historical fiber cache for reference args.
                arguments = {"calculator_steps": re.findall(r"<<([^>]*)>>", originals[q]["answer"]),
                             "tool_target": None, "source": cfg["source"],
                             "status": "requires_argument_target_conversion"}
            out.append({"id": row_id, "input": {"question": q}, "metadata": {"group": row_id},
                        "answer": r["answer_value"], "arguments": arguments})
        splits[split] = out
    assert len(splits["validation"]) == 446 and len(splits["test"]) == 1319
    return write_task(root, "gsm8k", splits, {"config": cfg,
        "sources": {k: file_digest(cfg[k]) for k in ("source", "historical_train", "development", "test")},
        "historical_raw_rows": len(raw), "authentic_originals": len(train),
        "excluded_generated_rows": len(raw) - len(train),
        "correction": "6254 denotes originals without cached programs; authentic training pool is 7025."})


def prepare_superclevr(root, cfg):
    """Freeze small-scene sampling before any model fitting and keep every test question."""
    cache = Path(cfg["cache"])
    scenes = json.loads((cache / "scenes.json").read_text())
    scenes = {r["image_index"]: r for r in scenes}
    train_programs = json.loads((cache / "gold_programs_train_small.json").read_text())
    splits, source_hashes = {}, {}
    names = {"train": "train_small", "validation": "val_small", "test_small": "test_small", "test_big": "test_big"}
    for split, name in names.items():
        path = cache / f"questions_{name}.json"
        source_hashes[name] = file_digest(path)
        rows = json.loads(path.read_text())
        if split == "train":
            rows = random.Random(cfg["manifest_seed"]).sample(rows, cfg["train_questions"])
        out = []
        for r in rows:
            image_id = r["image_index"]
            if split == "train":
                assert 3 <= len(scenes[image_id]["objects"]) <= 6
                if str(r["answer"]).isdigit():
                    assert int(r["answer"]) <= 3
            out.append({"id": f"superclevr:{r['question_index']}",
                        "input": {"question": r["question"], "image_index": image_id},
                        "metadata": {"group": f"superclevr_image:{image_id}",
                                     "template": r["template"], "question_family": r["question_family_index"]},
                        "answer": r["answer"],
                        "arguments": {"program": train_programs[str(r["question_index"])],
                                      "scene_id": image_id, "tool_target": None,
                                      "source": "train_small programs and training scene annotations"}
                        if split == "train" else {}})
        splits[split] = out
    assert len(splits["test_small"]) == 16042 and len(splits["test_big"]) == 10355
    scene_ids = {r["input"]["image_index"] for r in splits["train"]}
    scene_entry = write_jsonl(Path(root) / "superclevr" / "train.scenes.jsonl",
                             [scenes[i] for i in sorted(scene_ids)])
    return write_task(root, "superclevr", splits, {"config": cfg, "sources": source_hashes,
        "training_scene_labels": scene_entry,
        "training_programs_sha256": file_digest(cache / "gold_programs_train_small.json"),
        "listing_source": {s: str(cache / f"listings_{s}.json") for s in ("train", "val", "test")},
        "feature_source": {s: str(cache / f"object_tokens_{s}.pt") for s in ("train", "val", "test")},
        "cache_cost_status": "must measure standalone cache construction before compute comparisons"})


def prepare_study(cfg):
    builders = {"clutrr": prepare_clutrr, "gsm8k": prepare_gsm8k, "superclevr": prepare_superclevr}
    manifests = {task: builders[task](cfg["output_dir"], values) for task, values in cfg["tasks"].items()}
    result = {"config": cfg, "tasks": manifests}
    path = Path(cfg["output_dir"]) / "manifest.json"
    path.write_text(json.dumps(result, indent=2))
    return result
