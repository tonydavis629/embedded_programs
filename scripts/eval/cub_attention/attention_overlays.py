#!/usr/bin/env python
"""Render the reader's attention onto the birds themselves.

One row per attribute category, one column pair per bird: where an *untrained* head looks next to
where the **exact answer-gradient** head looks, with the human part annotation marked. The map
drawn is the same quantity the metric scores — attention above what every query does — because the
shared component is the bird and the sink tokens, and carries no category.

    uv run python scripts/eval/cub_attention/attention_overlays.py configs/<dataset>/<timestamp>_cub_attention.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.backends.cuda.matmul.allow_tf32 = False

from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.grounding import (
    PART_NAMES, PART_OF_CATEGORY, load_bboxes, load_part_locs, token_grid)
from embedded_programs.cub.program import CUB_ROOT
from scripts.eval.cub_attention.attention_sources import build_reader, load_feature_rows

SHOW = ["head_pattern", "wing_color", "breast_color", "tail_pattern"]
LABEL = {"head_pattern": "head pattern", "wing_color": "wing color",
         "breast_color": "breast color", "tail_pattern": "tail pattern"}


def visible_part(locs_i, cat):
    """The keypoint this category is about, picking whichever side the annotator could see."""
    for name in PART_OF_CATEGORY[cat]:
        j = PART_NAMES.index(name)
        if locs_i[j, 2] > 0.5:
            return j
    return None


def pick_images(ids, paths, n, min_area=0.30, spread=37, root=CUB_ROOT):
    """Big, unoccluded birds whose shown parts are all annotated, one per species.

    ``spread`` walks the species list in strides so the panels are not two near-identical birds
    from the front of the alphabet."""
    locs, boxes = load_part_locs(root), load_bboxes(root)
    order = sorted(range(len(ids)), key=lambda r: ((int(paths[r].parent.name[:3]) * spread) % 200, r))
    out, seen = [], set()
    for row in order:
        i, p = ids[row], paths[row]
        species = p.parent.name
        if species in seen:
            continue
        with Image.open(p) as im:
            W, H = im.size
        _, _, bw, bh = boxes[i].tolist()
        if bw * bh / (W * H) < min_area:
            continue
        if any(visible_part(locs[i], c) is None for c in SHOW):
            continue
        out.append((row, i, p)); seen.add(species)
        if len(out) == n:
            break
    return sorted(out)


@torch.no_grad()
def contrast_maps(head, h, m, grid):
    """``[K, gh, gw]`` attention minus the mean over categories — what this query looks at that
    the others do not."""
    gw, gh = grid
    att = head.attention(h, m)[0, :, :gw * gh]
    return (att - att.mean(0, keepdim=True)).reshape(-1, gh, gw).cpu().numpy()


def upsample_contrast(a, size):
    """Historical E2B display recipe: positive contrast, panel p99.5, uint8 bilinear.

    No Gaussian smoothing is applied. Keep this shared with the synthetic geometry check.
    """
    a = np.clip(a, 0, None)
    a = np.clip(a / (np.percentile(a, 99.5) + 1e-12), 0, 1)
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8))
                      .resize(size, Image.Resampling.BILINEAR)) / 255.0


def _marker(ax, x, y, ms):
    """The human part annotation: a ring the heat map cannot hide behind."""
    ax.plot(x, y, "o", ms=ms, mfc="none", mec="white", mew=2.6)
    ax.plot(x, y, "o", ms=ms, mfc="none", mec="#111111", mew=1.1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    device = cfg.get("device", "cpu")
    torch.set_num_threads(cfg.get("cpu_threads", 4))

    d, ids, paths = load_feature_rows(cfg)
    db = load_bird_db(Path(cfg["database_root"]))
    tool = BirdIdentifier(db, rule=cfg["rule"]).to(device)
    heads = {name: build_reader(cfg["table1_checkpoint"], checkpoint, tool.value_mask,
                                hidden_width=d["hidden"].shape[-1], device=device,
                                expected_rule=cfg["rule"])
             for name, checkpoint in (("untrained", None), ("exact", cfg["table1_checkpoint"]))}
    render_maps(cfg, d, ids, paths, heads, db.categories)


@torch.no_grad()
def render_maps(cfg, d, ids, paths, heads, cats):
    """Render fixed image identities using the historical E2B recipe for every backbone."""
    device = cfg.get("device", "cpu")
    root = Path(cfg["database_root"])
    locs = load_part_locs(root)
    if "image_ids" in cfg:
        picks = [(ids.index(i), i, paths[ids.index(i)]) for i in cfg["image_ids"]]
    else:
        picks = pick_images(ids, paths, cfg["n_birds"], root=root)
    print(f"birds: {[p.name for _, _, p in picks]}")

    nb, nc = len(picks), len(SHOW)
    fig = plt.figure(figsize=(3.0 * nb * 2, 2.05 * nc + 3.0))
    gs = fig.add_gridspec(nc + 1, 2 * nb, height_ratios=[1.55] + [1.0] * nc,
                          hspace=0.05, wspace=0.04)

    for bi, (row, img_id, path) in enumerate(picks):
        with Image.open(path) as im:
            im = im.convert("RGB")
        W, H = im.size
        gw, gh = token_grid(W, H, path=cfg["vlm"],
                            max_image_pixels=cfg.get("max_image_pixels"))
        h = d["hidden"][row:row + 1].to(device).float()
        m = d["mask"][row:row + 1].to(device).float()
        if int(m.sum()) != gw * gh:
            raise ValueError(f"image {img_id} grid {gw}x{gh} differs from feature mask")
        maps = {k: contrast_maps(v, h, m, (gw, gh)) for k, v in heads.items()}

        grey = np.asarray(im.convert("L").convert("RGB")).astype(float) / 255.0 * 0.72

        ax = fig.add_subplot(gs[0, 2 * bi:2 * bi + 2])
        ax.imshow(im); ax.set_axis_off()
        for c in SHOW:
            x, y, _ = locs[img_id][visible_part(locs[img_id], c)].tolist()
            _marker(ax, x, y, 10)
        ax.set_title(path.parent.name.split(".", 1)[1].replace("_", " "), fontsize=15, pad=8)

        for ci, cat in enumerate(SHOW):
            k = cats.index(cat)
            px, py, _ = locs[img_id][visible_part(locs[img_id], cat)].tolist()
            for ai, arm in enumerate(("untrained", "exact")):
                ax = fig.add_subplot(gs[ci + 1, 2 * bi + ai])
                # per-panel scale: categories differ by an order of magnitude in contrast
                # amplitude, and the panel is there to show *where*, not how much
                up = upsample_contrast(maps[arm][k], (W, H))
                heat = plt.cm.inferno(up)[..., :3]
                alpha = (up ** 1.35)[..., None]                         # let the bird show through
                ax.imshow(np.clip(grey * (1 - alpha) + heat * alpha, 0, 1))
                _marker(ax, px, py, 12)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#b8b8b8")
                if bi == 0 and ai == 0:
                    ax.set_ylabel(LABEL[cat], fontsize=14)
                if ci == nc - 1:
                    ax.set_xlabel("untrained" if arm == "untrained" else "answer gradient",
                                  fontsize=13, labelpad=5,
                                  color="#777777" if arm == "untrained" else "#237d3c")

    output = Path(cfg["maps_png"])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
