#!/usr/bin/env python
"""Does the answer gradient teach the reader *where to look*?

The reader is trained on ``-log P(gold species)`` alone. CUB-200-2011 also ships 15 human part
keypoints per image that the model never sees. This script reads those two things against each
other: reshape each category query's cross-attention to the image's token grid, and ask whether
the query's mass lands on the part its attribute is about.

The floor is a **shuffled category->part mapping**, not uniform chance: every part is on the same
bird, so "looks at the bird" must be worth nothing. Arms are compared on the same frozen read,
so any difference is what the training seam taught.

    uv run python scripts/eval/cub_attention/attention_grounding.py configs/<dataset>/<timestamp>_cub_attention.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.backends.cuda.matmul.allow_tf32 = False

from embedded_programs.evaluation.stats import binomial_ci
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.grounding import (
    GLOBAL_CATEGORIES, assignment_rates, attention_spread, centroid_error, cub_split,
    load_bboxes, load_part_locs, part_assignment, parts_in_grid, token_grid)
from scripts.eval.cub_attention.attention_sources import build_reader, load_feature_rows


def arm_rule(config, arm):
    """Use each reader's trained bird-scoring rule when reporting species accuracy."""
    return arm.get("rule", config["rule"])


def image_geometry(ids, paths, device, *, vlm, root=None, max_image_pixels=None):
    """Per-image token grid, parts in grid coordinates, and the bird's diagonal in grid cells."""
    from embedded_programs.cub.program import CUB_ROOT
    root = Path(root) if root is not None else CUB_ROOT
    locs, boxes = load_part_locs(root), load_bboxes(root)
    grids, parts, diags = [], [], []
    for i, p in zip(ids, paths):
        with Image.open(p) as im:
            W, H = im.size
        gw, gh = token_grid(W, H, path=vlm, max_image_pixels=max_image_pixels)
        grids.append((gw, gh))
        parts.append(parts_in_grid(locs[i].unsqueeze(0), (W, H), (gw, gh))[0])
        _, _, bw, bh = boxes[i].tolist()
        diags.append(((bw / W * gw) ** 2 + (bh / H * gh) ** 2) ** 0.5)
    return grids, torch.stack(parts).to(device), torch.tensor(diags, device=device)


@torch.no_grad()
def grounding(head, hidden, mask, grids, parts, diags, cats, *, sigma, n_perm, batch, device,
              contrast=True, shift_parts=False):
    """Sum the assignment counts and centroid errors over every grid shape in the split."""
    buckets = defaultdict(list)
    for i, g in enumerate(grids):
        buckets[g].append(i)

    K = len(cats)
    acc = {"hit": torch.zeros(K), "scored": torch.zeros(K), "rank_sum": torch.zeros(K),
           "perm_hit": torch.zeros(n_perm), "perm_scored": torch.zeros(n_perm),
           "perm_rank_sum": torch.zeros(n_perm)}
    err_sum, err_n = torch.zeros(K, device=device), torch.zeros(K, device=device)
    spread_sum, spread_n = torch.zeros(K, device=device), 0

    for (gw, gh), idx in buckets.items():
        T = gw * gh
        # Pair whole grid groups before batching, never the last short batch with itself.
        # A singleton has no different-image partner at the same geometry.
        if shift_parts and len(idx) < 2:
            continue
        partners = torch.tensor(idx).roll(1) if shift_parts else None
        for s in range(0, len(idx), batch):
            b = torch.tensor(idx[s:s + batch])
            h = hidden[b].to(device).float()
            m = mask[b].to(device).float()
            assert (m.sum(-1) == T).all(), f"grid {gw}x{gh} differs from live tokens"
            att = head.attention(h, m)[:, :, :T]                          # [B, K, T], rows sum to 1
            pg = parts[partners[s:s + len(b)]] if shift_parts else parts[b]
            a = part_assignment(att, cats, pg, (gw, gh), sigma=sigma, n_perm=n_perm,
                                contrast=contrast)
            for k in acc:
                acc[k] += a[k].float()
            e = centroid_error(att, cats, parts[b], (gw, gh), diags[b])    # [B, K]
            ok = torch.isfinite(e)
            err_sum += (e * ok).nan_to_num().sum(0); err_n += ok.sum(0)
            spread_sum += attention_spread(att).sum(0); spread_n += len(b)

    out = assignment_rates(acc)
    if shift_parts:
        out['pairing'] = 'whole-grid cyclic shift; singleton grids excluded'
        out['excluded_singleton_images'] = sum(len(idx) == 1 for idx in buckets.values())
    out["accuracy_ci"] = binomial_ci(int(acc["hit"].sum()), out["n"])
    out["lift"] = out["accuracy"] - out["permuted"]
    out["z_vs_permuted"] = out["lift"] / max(out["permuted_sd"], 1e-9)
    out["per_category"] = {
        c: {"accuracy": (acc["hit"][k] / acc["scored"][k]).item() if acc["scored"][k] else None,
            "n": int(acc["scored"][k]),
            "centroid_err": (err_sum[k] / err_n[k]).item() if err_n[k] else None,
            "spread_bits": (spread_sum[k] / spread_n).item()}
        for k, c in enumerate(cats)}
    live = [k for k, c in enumerate(cats) if c not in GLOBAL_CATEGORIES]
    glob = [k for k, c in enumerate(cats) if c in GLOBAL_CATEGORIES]
    out["centroid_err"] = (err_sum[live].sum() / err_n[live].sum()).item()
    out["spread_local_bits"] = (spread_sum[live].sum() / (spread_n * len(live))).item()
    out["spread_global_bits"] = (spread_sum[glob].sum() / (spread_n * len(glob))).item()
    return out


@torch.no_grad()
def species_accuracy(head, tool, hidden, mask, label, *, commit: bool, batch, device):
    """The arm's own deployed readout, so grounding can be read against what it scores."""
    ok = []
    for s in range(0, hidden.shape[0], batch):
        p = head.posterior(hidden[s:s + batch].to(device).float(), mask[s:s + batch].to(device).float())
        if commit:
            p = tool.commit(p)
        ok.append((tool(p).argmax(-1) == label[s:s + batch].to(device)).cpu())
    return torch.cat(ok).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    device = cfg.get("device", "cpu")
    torch.set_num_threads(cfg.get("cpu_threads", 4))

    d, ids, paths = load_feature_rows(cfg)
    hidden, mask = d["hidden"], d["mask"]
    _, _, label = cub_split("test", root=Path(cfg["database_root"]))
    print(f"test: {len(ids)} images", flush=True)

    db = load_bird_db(Path(cfg["database_root"]))
    cats = db.categories
    grids, parts, diags = image_geometry(ids, paths, device, vlm=cfg["vlm"],
        root=cfg["database_root"], max_image_pixels=cfg.get("max_image_pixels"))
    print(f"token grids: {len(set(grids))} shapes, e.g. {sorted(set(grids))[:5]}", flush=True)
    for i, grid in enumerate(grids):
        if int(mask[i].sum()) != grid[0] * grid[1]:
            raise ValueError(f"image {ids[i]} grid differs from feature mask")

    results = {}
    for arm in cfg["arms"]:
        name, checkpoint = arm["name"], arm.get("checkpoint")
        rule = arm_rule(cfg, arm)
        tool = BirdIdentifier(db, rule=rule).to(device)
        head = build_reader(cfg["table1_checkpoint"], checkpoint, tool.value_mask,
                            hidden_width=hidden.shape[-1], device=device,
                            expected_rule=rule)
        r = grounding(head, hidden, mask, grids, parts, diags, cats, sigma=cfg["sigma"],
                      n_perm=cfg["n_perm"], batch=cfg["batch"], device=device)
        # the same measurement without the shared-component subtraction, to show it is not the
        # subtraction that manufactures the result
        r["plain"] = grounding(head, hidden, mask, grids, parts, diags, cats, sigma=cfg["sigma"],
                               n_perm=cfg["n_perm"], batch=cfg["batch"], device=device, contrast=False)
        # Score maps against a different image's parts in the same whole grid group.
        # Singletons have no eligible partner; batch boundaries never change the pairing.
        r["cross_image"] = grounding(head, hidden, mask, grids, parts, diags, cats, sigma=cfg["sigma"],
                                     n_perm=8, batch=cfg["batch"], device=device, shift_parts=True)
        r["species_accuracy"] = species_accuracy(
            head, tool, hidden, mask, label, commit=arm.get("commit", False),
            batch=cfg["batch"], device=device)
        r["checkpoint"], r["rule"] = checkpoint, rule
        results[name] = r
        print(f"{name:14s} part-assignment {r['accuracy']:.4f} vs shuffled {r['permuted']:.4f} "
              f"(+{r['lift']:.4f}, {r['z_vs_permuted']:5.1f} sd)  rank {r['rank']:.3f}  "
              f"centroid-err {r['centroid_err']:.3f}  species {r['species_accuracy']:.4f}"
              f"\n{'':14s} floors: shuffled-map {r['permuted']:.4f}  cross-image "
              f"{r['cross_image']['accuracy']:.4f}  |  rank {r['rank']:.3f} vs perm "
              f"{r['rank_permuted']:.3f} / cross {r['cross_image']['rank']:.3f}  |  no-contrast "
              f"{r['plain']['accuracy']:.4f} vs {r['plain']['permuted']:.4f}", flush=True)

    out = Path(cfg["grounding_json"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg, "arms": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
