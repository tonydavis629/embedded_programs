#!/usr/bin/env python
"""Zero-shot object listing: the object serializer, with no scene supervision.

For every image of a split, Qwen3.5-4B lists the vehicles as JSON (box on its 0-1000 grid,
color, material, size, type). A second, teacher-forced pass over the generated text reads the
model's own next-token distribution at each attribute value (color, material, size; shape is
kept as written since several shape names share a first token), which is the conditional object
belief. Writes ``listings_{split}.json`` with, per image, the objects (box in native pixels,
attributes, and per-attribute distributions).

    uv run python scripts/data/superclevr/list_scenes.py configs/<dataset>/<ts>_superclevr_listings.yaml
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.data.dataset import IMAGE_SIZE
from embedded_programs.config.cli import load_cli_config
from embedded_programs.superclevr.reader.vlm import chat, load_image, load_vlm
from embedded_programs.superclevr.reader.listing_serializer import (
    PROMPT, attribute_beliefs, first_tokens, serialize_listing,
)

COMPACT = PROMPT


def main() -> None:
    cfg = load_cli_config(description=__doc__)
    device = cfg.device
    model, processor = load_vlm(cfg.model_path, read_layer=None, device=device)
    model.eval()
    size = (IMAGE_SIZE[0] * cfg.scale, IMAGE_SIZE[1] * cfg.scale)
    processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": size[0] * size[1]}
    processor.image_processor.max_pixels = size[0] * size[1]
    tokens = first_tokens(processor.tokenizer)
    out_dir = Path(cfg.output_dir)
    for split, (lo, hi) in cfg.splits.items():
        path = out_dir / f"listings_{split}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        todo = [i for i in range(lo, hi) if str(i) not in done]
        t = time.time()
        for s in range(0, len(todo), cfg.batch):
            chunk = todo[s:s + cfg.batch]
            images = [load_image(i).resize(size) for i in chunk]
            with torch.no_grad():
                inputs = chat(processor, images, [COMPACT] * len(chunk), generation=True, device=device)
                generated = model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False, use_cache=True)
            # the chat template strips assistant content, so strip here too or the tail misaligns
            texts = [processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                     for ids in generated[:, inputs["input_ids"].shape[1]:]]
            beliefs = attribute_beliefs(model, processor, images, [COMPACT] * len(chunk), texts, device, tokens)
            for image, text, belief in zip(chunk, texts, beliefs):
                done[str(image)] = serialize_listing(text, belief)
            if (s // cfg.batch) % 10 == 0:
                path.write_text(json.dumps(done))
                rate = (s + len(chunk)) / (time.time() - t)
                print(f"{split}: {s + len(chunk)}/{len(todo)} images ({rate:.2f} img/s)", flush=True)
        path.write_text(json.dumps(done))
        print(f"{split}: wrote {len(done)} listings to {path}", flush=True)


if __name__ == "__main__":
    main()
