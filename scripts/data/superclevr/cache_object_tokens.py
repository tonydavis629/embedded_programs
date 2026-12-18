#!/usr/bin/env python
"""Cache the vision-tower tokens inside every listed object's box, at 2x resolution.

The part head reads parts where they are: the tokens of the object's own box (plus a one-token
margin), from the vision tower's output (local features; a linear probe on the token under an
object's centre reads its color at 0.93). Per split: ``object_tokens_{split}.pt`` with a flat
``tokens [T_total, H]`` (bf16), per image/object token ranges, and each token's position
normalized inside its box. Images whose listing is missing are skipped; rerun to fill in.

    uv run python scripts/data/superclevr/cache_object_tokens.py configs/<dataset>/<ts>_superclevr_object_tokens.yaml
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.data.dataset import IMAGE_SIZE  # noqa: E402
from embedded_programs.config.cli import load_cli_config  # noqa: E402
from embedded_programs.superclevr.reader.listing_belief import listing_boxes, load_listings  # noqa: E402
from embedded_programs.superclevr.reader.vlm import inner_model, load_image, load_vlm  # noqa: E402

from embedded_programs.superclevr.reader.crop_features import GRID, CropCache


@torch.no_grad()
def main() -> None:
    cfg = load_cli_config(description=__doc__)
    device = cfg.device
    model, processor = load_vlm(cfg.model_path, read_layer=1, device=device)
    size = (IMAGE_SIZE[0] * cfg.scale, IMAGE_SIZE[1] * cfg.scale)
    for split in cfg.splits:
        listings = load_listings(split, Path(cfg.cache_dir), cfg.get("suffix", ""))   # same suffix in and out
        images = sorted(listings)[: cfg.get("limit") or None]
        out_path = Path(cfg.cache_dir) / f"object_tokens_{split}{cfg.get('suffix', '')}.pt"
        cache = CropCache(scale=cfg.scale, margin_tokens=cfg.margin_tokens)
        t = time.time()
        for s in range(0, len(images), cfg.batch):
            chunk = images[s:s + cfg.batch]
            pixels = processor.image_processor(images=[load_image(i).resize(size) for i in chunk], return_tensors="pt")
            features = inner_model(model).get_image_features(
                pixels["pixel_values"].to(device, torch.bfloat16), pixels["image_grid_thw"].to(device),
                return_dict=True).pooler_output
            for image, feat in zip(chunk, features):
                assert feat.shape[0] == GRID[0] * GRID[1], feat.shape
                cache.append(image, feat, listing_boxes(listings[image], n_slots=cfg.n_slots))
            if (s // cfg.batch) % 20 == 0:
                print(f"{split}: {s + len(chunk)}/{len(images)} images, {cache.offset} tokens ({time.time() - t:.0f}s)", flush=True)
        torch.save(cache.payload(), out_path)
        print(f"{split}: wrote {cache.offset} tokens for {len(images)} images to {out_path}", flush=True)


if __name__ == "__main__":
    main()
