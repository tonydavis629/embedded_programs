"""Zero-shot listings -> the object side of a :class:`SceneBelief`, with no training.

Each listed vehicle fills one slot: presence 1, its attribute law the product of the VLM's own
per-attribute distributions (color, material, size from the teacher-forced pass; the written
type as a point mass on that fine shape), and relations from box geometry on the fixed CLEVR
camera (left/right by centre x, front/behind by box bottom), which reproduce gold relations at
0.97/0.95 (``scene_listing_gate``). Unlisted slots are absent. The part beliefs are the trained
part head's job; here every part starts inherited.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import Tensor

from embedded_programs.superclevr.program.programs import RELATIONS
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, AttributeSpace, SceneBelief
from embedded_programs.superclevr.data.dataset import (
    CACHE_ROOT, COLORS, FINE_SHAPES, IMAGE_SIZE, MATERIALS, SHAPE_DISPLAY, SIZES)

DISPLAY_TO_FINE = {SHAPE_DISPLAY.get(s, s): s for s in FINE_SHAPES}
ATTRIBUTE_VALUES = {"color": COLORS, "material": MATERIALS, "size": SIZES}


def load_listings(split: str, root: Path = CACHE_ROOT, suffix: str = "") -> dict[int, dict]:
    """``listings_{split}{suffix}.json``: the zero-shot listings, or with a suffix an analysis
    variant of them (``_ref`` = built from the reference scenes)."""
    return {int(k): v for k, v in json.loads((root / f"listings_{split}{suffix}.json").read_text()).items()}


def reference_listing(scene: dict) -> dict:
    """ANALYSIS ONLY. A listing built from the reference scene: one entry per object, its body
    attributes as point masses, its box the object's mask box and its relations the reference
    relations. Run through the same executor it bounds the listing's share of the error."""
    objects, boxes = [], []
    for obj in scene["objects"]:
        x, y, w, h = obj["bbox"]
        objects.append({k: obj[k] for k in ("color", "material", "size", "shape")}
                       | {"centre": [x + w / 2, y + h / 2], "bottom": y + h})
        boxes.append([x, y, x + w, y + h])
    return {"text": "", "objects": objects, "boxes": boxes, "relationships": scene["relationships"]}


def object_law(obj: dict, space: AttributeSpace = DEFAULT_SPACE) -> Tensor:
    """``[C]`` joint attribute law of one listed object: independent per-attribute laws, the
    written value as a point mass where the teacher-forced distribution is missing."""
    laws = []
    for attribute, values in space.attributes:
        if attribute == "shape":
            law = torch.zeros(len(values))
            fine = DISPLAY_TO_FINE.get(obj["shape"], obj["shape"])
            law[values.index(fine) if fine in values else 0] = 1.0
        else:
            belief = obj.get("belief", {}).get(attribute)
            if belief is None:
                law = torch.zeros(len(values))
                law[values.index(obj[attribute]) if obj[attribute] in values else 0] = 1.0
            else:
                law = torch.tensor(belief, dtype=torch.float32)
                law = law / law.sum()
        laws.append(law)
    joint = laws[0]
    for law in laws[1:]:
        joint = (joint[:, None] * law[None, :]).reshape(-1)
    return joint


def relations_from_boxes(objects: list[dict]) -> Tensor:
    """``[n, n, 4]`` hard relation bits from box geometry (CLEVR order: behind, front, left, right)."""
    n = len(objects)
    rel = torch.zeros(n, n, len(RELATIONS))
    for j in range(n):
        for k in range(n):
            if j == k:
                continue
            xj, xk = objects[j]["centre"][0], objects[k]["centre"][0]
            yj, yk = objects[j]["bottom"], objects[k]["bottom"]
            rel[j, k, RELATIONS.index("left")] = float(xk < xj)
            rel[j, k, RELATIONS.index("right")] = float(xk > xj)
            rel[j, k, RELATIONS.index("front")] = float(yk > yj)
            rel[j, k, RELATIONS.index("behind")] = float(yk < yj)
    return rel


def listing_belief(listing: dict, n_slots: int = 10, space: AttributeSpace = DEFAULT_SPACE) -> SceneBelief:
    """One image's listing -> ``SceneBelief`` with ``R = 1`` and no parts (all inherited later).
    Relations come from box geometry, or from the listing's own ``relationships`` (reference listings)."""
    objects = listing["objects"][:n_slots]
    presence = torch.zeros(1, n_slots)
    attrs = torch.zeros(1, n_slots, space.n_combos)
    attrs[0, :, 0] = 1.0
    rel = torch.zeros(1, n_slots, n_slots, len(RELATIONS))
    for k, obj in enumerate(objects):
        presence[0, k] = 1.0
        attrs[0, k] = object_law(obj, space)
    n = len(objects)
    if "relationships" in listing:
        for r, name in enumerate(RELATIONS):
            for j, targets in enumerate(listing["relationships"][name][:n]):
                rel[0, j, [t for t in targets if t < n], r] = 1.0
    else:
        rel[0, :n, :n] = relations_from_boxes(objects)
    return SceneBelief(presence, attrs, rel)


_BOX = re.compile(r'"bbox_2d":\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]')


def listing_boxes(listing: dict, n_slots: int = 10) -> Tensor:
    """``[K, 4]`` (x1, y1, x2, y2) in native pixels of every listed object (zeros for empty
    slots): the listing's own ``boxes`` when it carries them, else read back from the stored
    JSON text (the model writes boxes on a 0-1000 grid)."""
    boxes = torch.zeros(n_slots, 4)
    if "boxes" in listing:
        given = torch.tensor(listing["boxes"][:n_slots], dtype=torch.float32).reshape(-1, 4)
        boxes[: len(given)] = given
        return boxes
    scale = torch.tensor([IMAGE_SIZE[0], IMAGE_SIZE[1]] * 2) / 1000
    for k, match in enumerate(_BOX.finditer(listing["text"])):
        if k == n_slots:
            break
        boxes[k] = torch.tensor([float(v) for v in match.groups()]) * scale
    return boxes


__all__ = ["listing_belief", "listing_boxes", "load_listings", "object_law", "reference_listing", "relations_from_boxes"]
