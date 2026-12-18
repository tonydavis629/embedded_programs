"""Freeze shared manifests and keep model inputs physically separate from supervision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path) -> list[dict]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verified(descriptor) -> list[dict]:
    """Rows of a frozen JSONL artifact whose recorded hash still matches."""
    path = Path(descriptor['path'])
    if file_digest(path) != descriptor['sha256']:
        raise ValueError(f'frozen artifact changed: {path}')
    return read_jsonl(path)


def write_jsonl(path, rows) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": str(path.resolve()), "sha256": file_digest(path)}


def run_stem(plan, cohort, method):
    """Run name of one native tool-call rerun. An explicitly named retry preserves the failed run
    and its accounting, and a cohort stamp lets a revised cohort replace its own runs without
    renaming the other cohorts."""
    return cohort.get('run_stems', {}).get(method.lower(),
        f"{cohort.get('stamp', plan['stamp'])}_native_{method.lower()}_{cohort['task']}_{cohort['backbone']}")


def write_task(root, task: str, splits: dict[str, list[dict]], provenance: dict) -> dict:
    """Audit split IDs/public inputs/groups before writing any task files.

    The builder alone sees source annotations. Evaluation exports only answer-key sidecars
    for the final scoring boundary; it never exports reference programs/scene arguments.
    """
    keys = {}
    for name, rows in splits.items():
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate row IDs in {task}/{name}")
        keys[name] = {"ID": set(ids), "input": {digest(r["input"]) for r in rows},
                      "group": {r["metadata"]["group"] for r in rows}}
    for i, left in enumerate(keys):
        for right in list(keys)[i + 1:]:
            # Multiple explicitly named test slices may share a group, but never training/dev.
            if left.startswith("test") and right.startswith("test"):
                continue
            for kind in keys[left]:
                overlap = keys[left][kind] & keys[right][kind]
                if overlap:
                    raise ValueError(f"{task}: {kind} overlap between {left}/{right}: {len(overlap)}")
    manifest = {"task": task, "provenance": provenance, "splits": {}}
    directory = Path(root) / task
    for name, rows in splits.items():
        public = [{k: r[k] for k in ("id", "input", "metadata")} for r in rows]
        info = {"n": len(rows), "groups": len(keys[name]["group"]),
                "inputs": write_jsonl(directory / f"{name}.inputs.jsonl", public),
                "answers": write_jsonl(directory / f"{name}.answers.jsonl",
                                       [{"id": r["id"], "answer": r["answer"]} for r in rows])}
        if name == "train":
            info["arguments"] = write_jsonl(directory / "train.arguments.jsonl",
                                            [{"id": r["id"], **r["arguments"]} for r in rows])
            info["argument_targets_available"] = sum(bool(r["arguments"].get("tool_target")) for r in rows)
        manifest["splits"][name] = info
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_inputs(manifest: dict, split: str) -> list[dict]:
    entry = manifest["splits"][split]["inputs"]
    if file_digest(entry["path"]) != entry["sha256"]:
        raise ValueError(f"changed input manifest: {entry['path']}")
    return read_jsonl(entry["path"])


def training_labels(manifest: dict, *, programs: bool) -> dict:
    """Answer-only training never opens an argument-label file."""
    entry = manifest["splits"]["train"]
    answers = {r["id"]: {"answer": r["answer"]} for r in read_jsonl(entry["answers"]["path"])}
    if programs:
        for row in read_jsonl(entry["arguments"]["path"]):
            answers[row["id"]].update({k: v for k, v in row.items() if k != "id"})
    return answers
