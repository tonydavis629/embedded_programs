"""Audited feature and reader loading shared by the CUB attention panels."""

import json
from pathlib import Path

import torch

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.cub.grounding import cub_split
from embedded_programs.cub.reader import AttributeReadHead


def _checked_path(entry):
    path = Path(entry["path"])
    if file_digest(path) != entry["sha256"]:
        raise ValueError(f"SHA256 differs for {path}")
    return path


def load_feature_rows(config, split="test"):
    """Load input-only cached states in the official CUB order used by Table 1."""
    manifest_path = Path(config["manifest"])
    summary = json.loads(Path(config["feature_summary"]).read_text())
    if file_digest(manifest_path) != summary["manifest_sha256"]:
        raise ValueError("feature summary and image manifest differ")
    manifest = json.loads(manifest_path.read_text())
    inputs_path = Path(manifest["splits"][split]["inputs"]["path"])
    public_rows = [json.loads(line) for line in inputs_path.read_text().splitlines()]
    cache = torch.load(_checked_path(summary["features"][split]), map_location="cpu",
                       mmap=True, weights_only=True)
    if set(cache) != {"hidden", "mask", "image_ids"}:
        raise ValueError("feature cache must contain only input tensors")
    ids, paths, _ = cub_split(split, root=Path(config["database_root"]))
    source_ids = [row["input"]["image_id"] for row in public_rows]
    if cache["image_ids"].tolist() != ids or source_ids != ids:
        raise ValueError("feature, manifest or official image order differs")
    for row, path in zip(public_rows, paths, strict=True):
        if "image_path" in row["input"] and Path(row["input"]["image_path"]) != path:
            raise ValueError("manifest image path differs from official split")
    return cache, ids, paths


def build_reader(reference, checkpoint, value_mask, *, hidden_width, device,
                 expected_rule=None):
    """Recreate the Table 1 architecture; optionally load one seam's frozen weights."""
    ref = torch.load(_checked_path(reference), map_location="cpu", weights_only=True)
    args = ref["args"]
    torch.manual_seed(args["seed"])
    head = AttributeReadHead(n_cats=value_mask.shape[0], n_values=value_mask.shape[1],
                             value_mask=value_mask, hidden=hidden_width, dim=args["dim"],
                             n_layers=args["layers"]).to(device)
    if checkpoint is not None:
        saved = ref if checkpoint == reference else torch.load(
            _checked_path(checkpoint), map_location="cpu", weights_only=True)
        if expected_rule is not None and saved["args"]["rule"] != expected_rule:
            raise ValueError("checkpoint rule differs from grounding arm")
        head.load_state_dict(saved["head"])
    return head.eval()
