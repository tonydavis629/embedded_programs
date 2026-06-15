from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from embedded_programs.compiled_models.arc.grid_primitives import (
    NUM_COLORS,
    NUM_PRIMITIVES,
    PRIMITIVE_NAMES,
    Rotation90,
    Rotation180,
    Rotation270,
    ReflectionH,
    ReflectionV,
    ColorSubstitution,
    BorderExtraction,
    GravityDrop,
    FloodFill,
    Tiling,
    Translation,
    ConnectedComponents,
    PatternSymmetry,
    Crop,
    Scale,
    MaskApply,
    ExtractObject,
    FillRectangle,
    CopyRegion,
    GridSplit,
    DrawLine,
)
from embedded_programs.data.arc import ARCTask, Grid

SINGLE_STEP_PRIMITIVES = [
    "rotation90",
    "rotation180",
    "rotation270",
    "reflection_h",
    "reflection_v",
    "border_extraction",
    "gravity_drop",
    "connected_components",
    "pattern_symmetry",
]

PARAMETERIZED_PRIMITIVES = [
    "color_substitution",
    "translation",
    "crop",
    "scale",
    "flood_fill",
    "mask_apply",
    "tiling",
    "extract_object",
    "fill_rectangle",
    "copy_region",
    "grid_split",
    "draw_line",
]

MAX_SYNTHETIC_GRID = 10
MIN_SYNTHETIC_GRID = 3


@dataclass
class SyntheticARCTask:
    task: ARCTask
    primitive_sequence: list[str]
    primitive_indices: list[int]


def random_grid(rng: random.Random, h: int | None = None, w: int | None = None, n_colors: int = 5) -> Grid:
    if h is None:
        h = rng.randint(MIN_SYNTHETIC_GRID, MAX_SYNTHETIC_GRID)
    if w is None:
        w = rng.randint(MIN_SYNTHETIC_GRID, MAX_SYNTHETIC_GRID)
    colors = list(range(n_colors))
    return [[rng.choice(colors) for _ in range(w)] for _ in range(h)]


def _run_primitive_module(prim_cls: type, grid_t: torch.Tensor, params: torch.Tensor | None = None) -> Grid:
    out = prim_cls()(grid_t, params)
    return out.argmax(dim=-1).squeeze(0).tolist()


def apply_primitive_to_grid(name: str, grid: Grid, rng: random.Random) -> Grid | None:
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    grid_t = torch.tensor(grid, dtype=torch.long).unsqueeze(0)

    if name == "rotation90":
        return _run_primitive_module(Rotation90, grid_t)
    elif name == "rotation180":
        return _run_primitive_module(Rotation180, grid_t)
    elif name == "rotation270":
        return _run_primitive_module(Rotation270, grid_t)
    elif name == "reflection_h":
        return _run_primitive_module(ReflectionH, grid_t)
    elif name == "reflection_v":
        return _run_primitive_module(ReflectionV, grid_t)
    elif name == "border_extraction":
        return _run_primitive_module(BorderExtraction, grid_t)
    elif name == "gravity_drop":
        return _run_primitive_module(GravityDrop, grid_t)
    elif name == "connected_components":
        return _run_primitive_module(ConnectedComponents, grid_t)
    elif name == "pattern_symmetry":
        return _run_primitive_module(PatternSymmetry, grid_t)
    elif name == "color_substitution":
        src = rng.randint(0, NUM_COLORS - 1)
        tgt = rng.randint(0, NUM_COLORS - 1)
        while tgt == src:
            tgt = rng.randint(0, NUM_COLORS - 1)
        return [[tgt if c == src else c for c in row] for row in grid]
    elif name == "translation":
        dy = rng.randint(-h // 2, h // 2)
        dx = rng.randint(-w // 2, w // 2)
        params = torch.tensor([[float(dy), float(dx)] + [0.0] * (2 * NUM_COLORS - 2)])
        return _run_primitive_module(Translation, grid_t, params)
    elif name == "crop":
        r0 = rng.randint(0, max(0, h - 2))
        c0 = rng.randint(0, max(0, w - 2))
        r1 = rng.randint(r0 + 1, h)
        c1 = rng.randint(c0 + 1, w)
        return [row[c0:c1] for row in grid[r0:r1]]
    elif name == "scale":
        factor = rng.randint(2, 3)
        if h * factor > 30 or w * factor > 30:
            return None
        params = torch.tensor([[float(factor)] + [0.0] * (2 * NUM_COLORS - 1)])
        return _run_primitive_module(Scale, grid_t, params)
    elif name == "flood_fill":
        colors_present = set()
        for row in grid:
            colors_present.update(row)
        if len(colors_present) < 2:
            return None
        colors_list = sorted(colors_present)
        seed_color = rng.choice(colors_list)
        fill_color = rng.choice([c for c in range(NUM_COLORS) if c != seed_color])
        result = [row[:] for row in grid]
        for r in range(h):
            for c in range(w):
                if result[r][c] == seed_color:
                    result[r][c] = fill_color
        return result
    elif name == "mask_apply":
        colors_present = set()
        for row in grid:
            colors_present.update(row)
        if len(colors_present) < 2:
            return None
        mask_color = rng.choice(sorted(colors_present))
        return [[c if c == mask_color else 0 for c in row] for row in grid]
    elif name == "tiling":
        th = rng.randint(2, 3)
        tw = rng.randint(2, 3)
        if h * th > 30 or w * tw > 30:
            return None
        result = []
        for _ in range(th):
            for row in grid:
                result.append(row * tw)
        return result
    elif name == "extract_object":
        colors_present = set()
        for row in grid:
            colors_present.update(row)
        non_bg = [c for c in colors_present if c != 0]
        if not non_bg:
            return None
        target = rng.choice(non_bg)
        rows_with = [r for r in range(h) if any(grid[r][c] == target for c in range(w))]
        cols_with = [c for c in range(w) if any(grid[r][c] == target for r in range(h))]
        if not rows_with or not cols_with:
            return None
        r0, r1 = min(rows_with), max(rows_with) + 1
        c0, c1 = min(cols_with), max(cols_with) + 1
        return [row[c0:c1] for row in grid[r0:r1]]
    elif name == "fill_rectangle":
        r0 = rng.randint(0, max(0, h - 2))
        c0 = rng.randint(0, max(0, w - 2))
        r1 = rng.randint(r0 + 1, h)
        c1 = rng.randint(c0 + 1, w)
        color = rng.randint(0, NUM_COLORS - 1)
        result = [row[:] for row in grid]
        for r in range(r0, r1):
            for c in range(c0, c1):
                result[r][c] = color
        return result
    elif name == "copy_region":
        if h < 3 or w < 3:
            return None
        region_h = rng.randint(1, h // 2)
        region_w = rng.randint(1, w // 2)
        sr = rng.randint(0, h - region_h)
        sc = rng.randint(0, w - region_w)
        dr = rng.randint(0, h - region_h)
        dc = rng.randint(0, w - region_w)
        result = [row[:] for row in grid]
        for r in range(region_h):
            for c in range(region_w):
                result[dr + r][dc + c] = grid[sr + r][sc + c]
        return result
    elif name == "grid_split":
        if h < 3:
            return None
        sep_row = rng.randint(1, h - 2)
        sep_color = rng.randint(1, NUM_COLORS - 1)
        result_grid = [row[:] for row in grid]
        result_grid[sep_row] = [sep_color] * w
        return result_grid[:sep_row]
    elif name == "draw_line":
        r0 = rng.randint(0, h - 1)
        c0 = rng.randint(0, w - 1)
        r1 = rng.randint(0, h - 1)
        c1 = rng.randint(0, w - 1)
        color = rng.randint(1, NUM_COLORS - 1)
        result = [row[:] for row in grid]
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc_dir = 1 if c0 < c1 else -1
        err = dr - dc
        cr, cc = r0, c0
        for _ in range(dr + dc + 1):
            if 0 <= cr < h and 0 <= cc < w:
                result[cr][cc] = color
            if cr == r1 and cc == c1:
                break
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                cr += sr
            if e2 < dr:
                err += dr
                cc += sc_dir
        return result
    else:
        return None


def generate_single_primitive_task(
    rng: random.Random,
    primitive_name: str | None = None,
) -> SyntheticARCTask | None:
    if primitive_name is None:
        all_prims = SINGLE_STEP_PRIMITIVES + PARAMETERIZED_PRIMITIVES
        primitive_name = rng.choice(all_prims)

    needs_square = primitive_name in ("rotation90", "rotation270")

    train_pairs: list[tuple[Grid, Grid]] = []
    test_pairs: list[tuple[Grid, Grid | None]] = []

    for i in range(4):
        if needs_square:
            dim = rng.randint(MIN_SYNTHETIC_GRID, MAX_SYNTHETIC_GRID)
            inp = random_grid(rng, h=dim, w=dim)
        else:
            inp = random_grid(rng)

        out = apply_primitive_to_grid(primitive_name, inp, rng)
        if out is None:
            return None

        if i < 3:
            train_pairs.append((inp, out))
        else:
            test_pairs.append((inp, out))

    prim_idx = PRIMITIVE_NAMES.index(primitive_name) if primitive_name in PRIMITIVE_NAMES else 0
    task = ARCTask(
        task_id=f"synth_{primitive_name}_{rng.randint(0, 999999):06d}",
        train=train_pairs,
        test=test_pairs,
    )
    return SyntheticARCTask(
        task=task,
        primitive_sequence=[primitive_name],
        primitive_indices=[prim_idx],
    )


def generate_composition_task(
    rng: random.Random,
    n_steps: int = 2,
) -> SyntheticARCTask | None:
    all_prims = SINGLE_STEP_PRIMITIVES + PARAMETERIZED_PRIMITIVES
    size_changing = {"crop", "scale", "tiling", "extract_object", "grid_split"}
    selected = []
    for s in range(n_steps):
        if s > 0 and selected[-1] in size_changing:
            safe = [p for p in all_prims if p not in size_changing]
            selected.append(rng.choice(safe) if safe else rng.choice(all_prims))
        else:
            selected.append(rng.choice(all_prims))

    needs_square = any(p in ("rotation90", "rotation270") for p in selected)

    train_pairs: list[tuple[Grid, Grid]] = []
    test_pairs: list[tuple[Grid, Grid | None]] = []

    for i in range(4):
        if needs_square:
            dim = rng.randint(MIN_SYNTHETIC_GRID, MAX_SYNTHETIC_GRID)
            inp = random_grid(rng, h=dim, w=dim)
        else:
            inp = random_grid(rng)

        current = inp
        for prim_name in selected:
            result = apply_primitive_to_grid(prim_name, current, rng)
            if result is None:
                return None
            current = result

        if i < 3:
            train_pairs.append((inp, current))
        else:
            test_pairs.append((inp, current))

    prim_indices = []
    for name in selected:
        idx = PRIMITIVE_NAMES.index(name) if name in PRIMITIVE_NAMES else 0
        prim_indices.append(idx)

    task = ARCTask(
        task_id=f"synth_comp{n_steps}_{rng.randint(0, 999999):06d}",
        train=train_pairs,
        test=test_pairs,
    )
    return SyntheticARCTask(
        task=task,
        primitive_sequence=selected,
        primitive_indices=prim_indices,
    )


class SyntheticARCGenerator:
    def __init__(self, seed: int = 2026):
        self.rng = random.Random(seed)

    def generate_batch(
        self,
        batch_size: int,
        max_steps: int = 3,
    ) -> list[SyntheticARCTask]:
        tasks: list[SyntheticARCTask] = []
        attempts = 0
        while len(tasks) < batch_size and attempts < batch_size * 10:
            attempts += 1
            n_steps = self.rng.randint(1, max_steps)
            if n_steps == 1:
                task = generate_single_primitive_task(self.rng)
            else:
                task = generate_composition_task(self.rng, n_steps)
            if task is not None:
                tasks.append(task)
        return tasks

    def __iter__(self):
        return self

    def __next__(self) -> SyntheticARCTask:
        while True:
            n_steps = self.rng.randint(1, 3)
            if n_steps == 1:
                task = generate_single_primitive_task(self.rng)
            else:
                task = generate_composition_task(self.rng, n_steps)
            if task is not None:
                return task
