"""Does the answer gradient teach the reader *where to look*?

The attribute reader is 28 cross-attention queries over the VLM's image tokens, and nothing in
training ever tells a query where its attribute lives on the bird — the only signal is
``-log P(gold species)``. CUB-200-2011 ships human part annotations (15 keypoints per image)
that the model never sees. That makes an independent question askable: after answer-only
training, does the ``bill_shape`` query look at the bill?

Two facts make the question well posed:

* the VLM's image soft tokens keep the vision tower's **row-major grid order**, and the grid is
  recoverable exactly from the image size (:func:`token_grid`), so an attention row reshapes to
  a spatial map;
* an earlier **E2B layer-18** intervention localized a marker within one cell 0.69 of the
  time against a 0.035 floor. That empirical locality result is not established for the
  other backbones merely by recovering their grids; their token states are contextual.

Nothing here is ever used as a training signal. The part annotations enter only as an
evaluation-time yardstick, the way a human would check the model's work.
"""
from __future__ import annotations

import functools
import math

import torch

from embedded_programs.cub.program import CUB_ROOT
from embedded_programs.cub.reader import VLM_PATH, image_token_id

PART_NAMES = ["back", "beak", "belly", "breast", "crown", "forehead", "left eye", "left leg",
              "left wing", "nape", "right eye", "right leg", "right wing", "tail", "throat"]

#: Which CUB keypoints an attribute category is *about*. Left/right pairs are both listed: the
#: annotation marks whichever side is visible, and a query cannot be asked to prefer one.
PART_OF_CATEGORY: dict[str, list[str]] = {
    "bill_shape":       ["beak"],
    "bill_length":      ["beak"],
    "bill_color":       ["beak"],
    "wing_color":       ["left wing", "right wing"],
    "wing_shape":       ["left wing", "right wing"],
    "wing_pattern":     ["left wing", "right wing"],
    "back_color":       ["back"],
    "back_pattern":     ["back"],
    "upperparts_color": ["back"],
    "underparts_color": ["belly", "breast"],
    "breast_color":     ["breast"],
    "breast_pattern":   ["breast"],
    "belly_color":      ["belly"],
    "belly_pattern":    ["belly"],
    "tail_shape":       ["tail"],
    "tail_pattern":     ["tail"],
    "upper_tail_color": ["tail"],
    "under_tail_color": ["tail"],
    "throat_color":     ["throat"],
    "nape_color":       ["nape"],
    "crown_color":      ["crown"],
    "forehead_color":   ["forehead"],
    "head_pattern":     ["crown", "forehead", "nape"],
    "eye_color":        ["left eye", "right eye"],
    "leg_color":        ["left leg", "right leg"],
}

#: Categories about the whole bird. They have no keypoint, so they are scored separately and are
#: the natural control: a grounded reader should spread these out, not point.
GLOBAL_CATEGORIES = {"size", "shape", "primary_color"}


# ---------------------------------------------------------------------------------------------
# geometry: image size -> token grid
# ---------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=3)
def _image_processor(path: str = VLM_PATH, max_image_pixels: int | None = None):
    from transformers import AutoProcessor
    from embedded_programs.superclevr.reader.vlm import limit_pixels
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if max_image_pixels is not None:
        limit_pixels(proc, max_image_pixels)
    return proc


@functools.lru_cache(maxsize=4096)
def token_grid(width: int, height: int, path: str = VLM_PATH,
               max_image_pixels: int | None = None) -> tuple[int, int]:
    """``(cols, rows)`` of image soft tokens the VLM emits for a ``width x height`` image.

    Ask the cache's processor rather than approximating its resize. Gemma exposes patch
    positions and a pooling kernel; Qwen exposes a THW grid and spatial merge size.
    Qwen's declared pixel budget must match feature extraction. Both emit row-major
    *merged* tokens even though Qwen's pre-merge patches are grouped in merge blocks.
    """
    from PIL import Image
    from embedded_programs.cub.reader import IMAGE_TOKEN, prepare_vlm_inputs
    proc = _image_processor(path, max_image_pixels)
    if proc.image_token == IMAGE_TOKEN['qwen'] and max_image_pixels is None:
        raise ValueError("Qwen geometry requires the feature cache's max_image_pixels")
    im = Image.new("RGB", (width, height))
    out = prepare_vlm_inputs(proc, [im], device="cpu")
    if "image_grid_thw" in out:
        frames, ph, pw = out["image_grid_thw"][0].tolist()
        assert frames == 1, "CUB geometry expects a still image"
        merge = proc.image_processor.merge_size
        gw, gh = pw // merge, ph // merge
    else:
        ipi = out["image_position_ids"][0]
        v = ipi[ipi[:, 0] >= 0]
        pool = proc.image_processor.pooling_kernel_size
        gw, gh = (int(v[:, 0].max()) + 1) // pool, (int(v[:, 1].max()) + 1) // pool
    n = int((out["input_ids"] == image_token_id(proc)).sum())
    assert gw * gh == n, f"{width}x{height}: grid {gw}x{gh} != {n} image tokens"
    return gw, gh


def cub_split(split: str, root=CUB_ROOT) -> tuple[list[int], list, torch.Tensor]:
    """``(image ids, image paths, 0-based class ids)`` for CUB's official train/test split.

    The one source of order for everything downstream: the hidden-state caches are written in this
    order, so row *i* of a cache is image ``ids[i]`` and its part annotations key off that id."""
    paths = {int(i): p for i, p in (l.split(" ", 1) for l in (root / "images.txt").read_text().splitlines())}
    label = {int(i): int(c) for i, c in (l.split() for l in (root / "image_class_labels.txt").read_text().splitlines())}
    want = 1 if split == "train" else 0
    ids = [int(i) for i, tr in (l.split() for l in (root / "train_test_split.txt").read_text().splitlines())
           if int(tr) == want]
    return (ids, [root / "images" / paths[i] for i in ids],
            torch.tensor([label[i] - 1 for i in ids], dtype=torch.long))


def load_part_locs(root=CUB_ROOT) -> dict[int, torch.Tensor]:
    """``image id -> [15, 3]`` of ``(x, y, visible)`` in the *original* image's pixels."""
    out: dict[int, torch.Tensor] = {}
    for line in (root / "parts/part_locs.txt").read_text().splitlines():
        i, p, x, y, vis = line.split()
        out.setdefault(int(i), torch.zeros(15, 3))[int(p) - 1] = torch.tensor(
            [float(x), float(y), float(vis)])
    return out


def load_bboxes(root=CUB_ROOT) -> dict[int, torch.Tensor]:
    """``image id -> (x, y, w, h)`` of the bird. Used only to put distances on a per-bird scale."""
    return {int(i): torch.tensor([float(x), float(y), float(w), float(h)])
            for i, x, y, w, h in (l.split() for l in (root / "bounding_boxes.txt").read_text().splitlines())}


def parts_in_grid(parts: torch.Tensor, size: tuple[int, int], grid: tuple[int, int]) -> torch.Tensor:
    """Pixel part locations ``[B, 15, 3]`` -> grid coordinates ``[B, 15, 3]`` of ``(col, row, visible)``.

    The tower resizes without letterboxing. Integer grid coordinates denote token centers,
    while image coordinates span the image edges: the first center is half a cell in.
    This matches the bilinear overlay's cell centers, including non-square grids.
    """
    gw, gh = grid
    W, H = size
    out = parts.clone()
    out[..., 0] = parts[..., 0] / W * gw - 0.5
    out[..., 1] = parts[..., 1] / H * gh - 0.5
    return out


# ---------------------------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------------------------
def _part_mass(att: torch.Tensor, parts_g: torch.Tensor, grid: tuple[int, int], sigma: float
               ) -> torch.Tensor:
    """``[B, K, T] x [B, 15, 3] -> [B, K, 15]`` attention mass near each part.

    A soft Gaussian window rather than a hard disc: parts sit a cell or two apart on a small
    grid, so a hard radius would make the score jump on sub-cell annotation jitter."""
    gw, gh = grid
    B, K, T = att.shape
    dev = att.device
    col = torch.arange(gw, device=dev).float().repeat(gh)                  # [T] row-major
    row = torch.arange(gh, device=dev).float().repeat_interleave(gw)
    d2 = ((col.view(1, 1, T) - parts_g[..., 0].unsqueeze(-1)) ** 2 +
          (row.view(1, 1, T) - parts_g[..., 1].unsqueeze(-1)) ** 2)        # [B, 15, T]
    w = torch.exp(-d2 / (2 * sigma ** 2))
    return torch.einsum("bkt,bpt->bkp", att, w)


def part_assignment(att: torch.Tensor, categories: list[str], parts_g: torch.Tensor,
                    grid: tuple[int, int], *, sigma: float = 1.0, n_perm: int = 64,
                    seed: int = 0, contrast: bool = True) -> dict:
    """Does each category query put its mass on its own part?

    ``att`` ``[B, K, T]`` head-averaged attention, ``categories`` the K category names,
    ``parts_g`` ``[B, 15, 3]`` parts in grid coordinates. Scores only the localizable categories
    whose part is annotated visible.

    Every part sits on the same bird, so "looks at the bird" is worth nothing here: the query has
    to pick its own part out of the other visible ones. The ``perm_*`` counts re-run the identical
    computation with the category->part mapping shuffled, which is the honest floor — it carries
    the bird's position, the parts' clustering and their visibility exactly as they are.

    ``contrast`` subtracts what every query does. Most of an attention map is query-independent —
    the bird itself, plus a few sink tokens that draw mass no matter what is asked (the same ones
    that dominate a raw perturbation read). Subtracting the mean over categories leaves *where
    this query looks differently from the others*, which is the only part that can carry a
    category. Without it the shared component buries the signal and the measured lift halves.

    Returns **counts**, not rates, so results from different grid shapes add up. The permutation
    draws are seeded, so the same shuffles are used in every bucket and can be summed too."""
    B, K, T = att.shape
    mass = _part_mass(att, parts_g, grid, sigma)                           # [B, K, 15]
    if contrast:
        mass = mass - mass.mean(1, keepdim=True)
    visible = parts_g[..., 2] > 0.5                                        # [B, 15]
    mass = mass.masked_fill(~visible.unsqueeze(1), float("-inf"))
    top = mass.argmax(-1)                                                  # [B, K]

    own = torch.zeros(K, len(PART_NAMES), dtype=torch.bool, device=att.device)
    for k, c in enumerate(categories):
        for p in PART_OF_CATEGORY.get(c, []):
            own[k, PART_NAMES.index(p)] = True

    def score(o: torch.Tensor):
        """``(hit, scored, rank)`` per (image, category) under the part mapping ``o``."""
        target = o.unsqueeze(0) & visible.unsqueeze(1)                     # [B, K, 15]
        scored = target.any(-1)                                            # has a visible target
        hit = target.gather(-1, top.unsqueeze(-1)).squeeze(-1) & scored
        # normalized rank: share of the other visible parts this query ranks below its own
        best_own = mass.masked_fill(~target, float("-inf")).max(-1).values
        n_vis = visible.sum(-1, keepdim=True)
        below = ((mass < best_own.unsqueeze(-1)) & visible.unsqueeze(1)).sum(-1)
        rank = below.float() / (n_vis - 1).clamp(min=1).float()
        return hit, scored, rank

    hit, scored, rank = score(own)
    g = torch.Generator().manual_seed(seed)
    perm_hit, perm_scored, perm_rank = [], [], []
    for _ in range(n_perm):
        idx = torch.randperm(K, generator=g).to(att.device)
        h, sc, rk = score(own[idx])
        perm_hit.append(int(h.sum())); perm_scored.append(int(sc.sum()))
        perm_rank.append(float((rk * sc).sum()))

    return {"hit": hit.sum(0).cpu(), "scored": scored.sum(0).cpu(),      # [K] counts per category
            "rank_sum": (rank * scored).sum(0).cpu(),
            "perm_hit": torch.tensor(perm_hit), "perm_scored": torch.tensor(perm_scored),
            "perm_rank_sum": torch.tensor(perm_rank)}


def assignment_rates(acc: dict) -> dict:
    """Summed :func:`part_assignment` counts -> the rates the figure reports."""
    n = int(acc["scored"].sum())
    ph, ps = acc["perm_hit"].float(), acc["perm_scored"].float()
    per_perm = (ph / ps.clamp(min=1))
    per_perm_rank = acc["perm_rank_sum"].float() / ps.clamp(min=1)
    return {"accuracy": int(acc["hit"].sum()) / max(n, 1),
            "permuted": per_perm.mean().item(),
            "permuted_sd": per_perm.std().item(),
            "rank": float(acc["rank_sum"].sum()) / max(n, 1),
            "rank_permuted": per_perm_rank.mean().item(),
            "rank_permuted_sd": per_perm_rank.std().item(),
            "n": n}


def centroid_error(att: torch.Tensor, categories: list[str], parts_g: torch.Tensor,
                   grid: tuple[int, int], bbox_diag_cells: torch.Tensor) -> torch.Tensor:
    """``[B, K]`` distance from each query's attention centroid to its own part, in bird-diagonals.

    ``nan`` where the category is global or its part is not annotated visible. Reported next to
    the assignment accuracy because the two fail differently: a query can rank its own part first
    and still sit far from it if its map is broad."""
    gw, gh = grid
    B, K, T = att.shape
    dev = att.device
    col = torch.arange(gw, device=dev).float().repeat(gh)
    row = torch.arange(gh, device=dev).float().repeat_interleave(gw)
    cx = att @ col                                                          # [B, K]
    cy = att @ row
    out = torch.full((B, K), float("nan"), device=dev)
    for k, c in enumerate(categories):
        ids = [PART_NAMES.index(p) for p in PART_OF_CATEGORY.get(c, [])]
        if not ids:
            continue
        pg = parts_g[:, ids]                                                # [B, n, 3]
        d = torch.hypot(pg[..., 0] - cx[:, k:k + 1], pg[..., 1] - cy[:, k:k + 1])
        d = d.masked_fill(pg[..., 2] < 0.5, float("inf")).min(-1).values    # nearest visible side
        out[:, k] = torch.where(torch.isfinite(d), d / bbox_diag_cells, torch.nan)
    return out


def attention_spread(att: torch.Tensor) -> torch.Tensor:
    """Entropy of each query's spatial map in bits, ``[B, K]`` — how peaked the read is."""
    p = att.clamp(min=1e-12)
    return -(p * p.log2()).sum(-1)


__all__ = ["PART_NAMES", "PART_OF_CATEGORY", "GLOBAL_CATEGORIES", "token_grid", "load_part_locs",
           "load_bboxes", "parts_in_grid", "part_assignment", "assignment_rates", "cub_split", "centroid_error", "attention_spread"]
