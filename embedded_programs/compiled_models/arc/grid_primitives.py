from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_GRID_DIM = 30
NUM_COLORS = 10
FIXPOINT_MAX_ITERS = 30
CONVERGENCE_THRESHOLD = 0.01


def _to_onehot(grid: torch.Tensor) -> torch.Tensor:
    if grid.dim() == 3:
        return F.one_hot(grid.long(), NUM_COLORS).float()
    return grid


def _from_onehot(grid: torch.Tensor) -> torch.Tensor:
    return grid.argmax(dim=-1)


def _4neighbor_mask(H: int, W: int, device: torch.device) -> torch.Tensor:
    N = H * W
    mask = torch.zeros(N, N, device=device, dtype=torch.bool)
    for r in range(H):
        for c in range(W):
            idx = r * W + c
            if r > 0:
                mask[idx, (r - 1) * W + c] = True
            if r < H - 1:
                mask[idx, (r + 1) * W + c] = True
            if c > 0:
                mask[idx, r * W + (c - 1)] = True
            if c < W - 1:
                mask[idx, r * W + (c + 1)] = True
    return mask


class GridPrimitive(nn.Module):
    name: str = "base"
    n_params: int = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


class ColorSubstitution(GridPrimitive):
    name = "color_substitution"
    n_params = 2

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        src_logits = params[:, :NUM_COLORS]
        tgt_logits = params[:, NUM_COLORS:2 * NUM_COLORS]
        src_attn = F.softmax(src_logits, dim=-1)
        tgt_attn = F.softmax(tgt_logits, dim=-1)
        src_match = torch.einsum("bhwc,bc->bhw", oh, src_attn)
        hard_match = (src_match > 0.5).float()
        match = hard_match + src_match - src_match.detach()
        tgt_color = tgt_attn.unsqueeze(1).unsqueeze(1).expand(B, H, W, C)
        result = oh * (1 - match.unsqueeze(-1)) + tgt_color * match.unsqueeze(-1)
        return result


class Rotation90(GridPrimitive):
    name = "rotation90"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        return torch.rot90(oh, k=1, dims=[1, 2])


class Rotation180(GridPrimitive):
    name = "rotation180"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        return torch.rot90(oh, k=2, dims=[1, 2])


class Rotation270(GridPrimitive):
    name = "rotation270"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        return torch.rot90(oh, k=3, dims=[1, 2])


class ReflectionH(GridPrimitive):
    name = "reflection_h"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        return oh.flip(2)


class ReflectionV(GridPrimitive):
    name = "reflection_v"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        return oh.flip(1)


class Translation(GridPrimitive):
    name = "translation"
    n_params = 2

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        if params is None:
            return oh
        B, H, W, C = oh.shape
        dy = params[:, 0]
        dx = params[:, 1]
        dy_int = dy.round().long()
        dx_int = dx.round().long()
        result = torch.zeros_like(oh)
        for b in range(B):
            dyi = int(dy_int[b].item())
            dxi = int(dx_int[b].item())
            src_r0 = max(0, -dyi)
            src_r1 = min(H, H - dyi)
            src_c0 = max(0, -dxi)
            src_c1 = min(W, W - dxi)
            dst_r0 = max(0, dyi)
            dst_r1 = min(H, H + dyi)
            dst_c0 = max(0, dxi)
            dst_c1 = min(W, W + dxi)
            rh = min(src_r1 - src_r0, dst_r1 - dst_r0)
            rw = min(src_c1 - src_c0, dst_c1 - dst_c0)
            if rh > 0 and rw > 0:
                result[b, dst_r0:dst_r0 + rh, dst_c0:dst_c0 + rw] = oh[b, src_r0:src_r0 + rh, src_c0:src_c0 + rw]
        return result


class Crop(GridPrimitive):
    name = "crop"
    n_params = 4

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        if params is None:
            return oh
        B, H, W, C = oh.shape
        r0 = params[:, 0].round().long().clamp(0, H - 1)
        c0 = params[:, 1].round().long().clamp(0, W - 1)
        r1 = params[:, 2].round().long().clamp(1, H)
        c1 = params[:, 3].round().long().clamp(1, W)
        results = []
        max_h, max_w = 0, 0
        for b in range(B):
            ri0, ci0 = int(r0[b].item()), int(c0[b].item())
            ri1, ci1 = int(r1[b].item()), int(c1[b].item())
            ri1 = max(ri1, ri0 + 1)
            ci1 = max(ci1, ci0 + 1)
            cropped = oh[b, ri0:ri1, ci0:ci1]
            results.append(cropped)
            max_h = max(max_h, cropped.shape[0])
            max_w = max(max_w, cropped.shape[1])
        padded = torch.zeros(B, max_h, max_w, C, device=oh.device, dtype=oh.dtype)
        for b, crop in enumerate(results):
            padded[b, :crop.shape[0], :crop.shape[1]] = crop
        return padded


class Scale(GridPrimitive):
    name = "scale"
    n_params = 1

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        if params is None:
            return oh
        B, H, W, C = oh.shape
        factor = params[:, 0].round().long().clamp(1, 5)
        results = []
        max_h, max_w = 0, 0
        for b in range(B):
            f = int(factor[b].item())
            scaled = oh[b].repeat_interleave(f, dim=0).repeat_interleave(f, dim=1)
            results.append(scaled)
            max_h = max(max_h, scaled.shape[0])
            max_w = max(max_w, scaled.shape[1])
        padded = torch.zeros(B, max_h, max_w, C, device=oh.device, dtype=oh.dtype)
        for b, s in enumerate(results):
            padded[b, :s.shape[0], :s.shape[1]] = s
        return padded


class FloodFill(GridPrimitive):
    name = "flood_fill"
    n_params = 2

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        fill_color_logits = params[:, :NUM_COLORS]
        seed_color_logits = params[:, NUM_COLORS:2 * NUM_COLORS]
        fill_attn = F.softmax(fill_color_logits, dim=-1)
        seed_attn = F.softmax(seed_color_logits, dim=-1)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            results = []
            for b in range(B):
                grid_flat = oh[b].reshape(H * W, C)
                color_ids = grid_flat.argmax(dim=-1)
                seed_match = torch.einsum("nc,c->n", grid_flat, seed_attn[b])
                filled = (seed_match > 0.5).float()
                adj = _4neighbor_mask(H, W, oh.device)
                same_color = (color_ids.unsqueeze(0) == color_ids.unsqueeze(1))
                spread_mask = adj & same_color

                for _ in range(FIXPOINT_MAX_ITERS):
                    neighbor_filled = (spread_mask.float() @ filled.unsqueeze(-1)).squeeze(-1)
                    new_filled = ((neighbor_filled > 0.5) | (filled > 0.5)).float()
                    if (new_filled - filled).abs().max() < CONVERGENCE_THRESHOLD:
                        break
                    filled = new_filled

                fill_target = fill_attn[b].unsqueeze(0).expand(H * W, C)
                out_flat = grid_flat * (1 - filled.unsqueeze(-1)) + fill_target * filled.unsqueeze(-1)
                results.append(out_flat.reshape(H, W, C))
            return torch.stack(results)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class ConnectedComponents(GridPrimitive):
    name = "connected_components"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            results = []
            for b in range(B):
                grid_flat = oh[b].reshape(H * W, C)
                color_ids = grid_flat.argmax(dim=-1)
                adj = _4neighbor_mask(H, W, oh.device)
                same_color = (color_ids.unsqueeze(0) == color_ids.unsqueeze(1))
                connectivity = adj & same_color

                labels = torch.arange(H * W, device=oh.device, dtype=torch.float32)
                for _ in range(FIXPOINT_MAX_ITERS):
                    neighbor_labels = labels.unsqueeze(0).expand(H * W, -1)
                    neighbor_labels = neighbor_labels.masked_fill(~connectivity, float("inf"))
                    min_neighbor = neighbor_labels.min(dim=-1).values
                    new_labels = torch.minimum(labels, min_neighbor)
                    if (new_labels - labels).abs().max() < CONVERGENCE_THRESHOLD:
                        break
                    labels = new_labels

                unique_labels = labels.unique()
                n_components = len(unique_labels)
                label_colors = torch.zeros(H * W, device=oh.device, dtype=torch.long)
                for i, lbl in enumerate(unique_labels):
                    label_colors[labels == lbl] = i % NUM_COLORS
                out = F.one_hot(label_colors, NUM_COLORS).float().reshape(H, W, C)
                results.append(out)
            return torch.stack(results)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class BorderExtraction(GridPrimitive):
    name = "border_extraction"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        color_ids = oh.argmax(dim=-1)

        is_border = torch.zeros(B, H, W, device=oh.device, dtype=torch.bool)
        if H > 1:
            is_border[:, :-1] |= (color_ids[:, :-1] != color_ids[:, 1:])
            is_border[:, 1:] |= (color_ids[:, 1:] != color_ids[:, :-1])
        if W > 1:
            is_border[:, :, :-1] |= (color_ids[:, :, :-1] != color_ids[:, :, 1:])
            is_border[:, :, 1:] |= (color_ids[:, :, 1:] != color_ids[:, :, :-1])

        border_float = is_border.float().unsqueeze(-1)
        result = oh * border_float
        bg = torch.zeros_like(oh)
        bg[..., 0] = 1.0
        result = result + bg * (1 - border_float)
        return result


class GravityDrop(GridPrimitive):
    name = "gravity_drop"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            results = []
            for b in range(B):
                color_ids = oh[b].argmax(dim=-1)
                for col in range(W):
                    column = color_ids[:, col]
                    non_bg = column[column != 0]
                    n_non_bg = len(non_bg)
                    new_col = torch.zeros(H, device=oh.device, dtype=torch.long)
                    if n_non_bg > 0:
                        new_col[H - n_non_bg:] = non_bg
                    color_ids[:, col] = new_col
                results.append(F.one_hot(color_ids, NUM_COLORS).float())
            return torch.stack(results)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class MaskApply(GridPrimitive):
    name = "mask_apply"
    n_params = 1

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        mask_color_logits = params[:, :NUM_COLORS]
        mask_attn = F.softmax(mask_color_logits, dim=-1)
        mask_match = torch.einsum("bhwc,bc->bhw", oh, mask_attn)
        mask = (mask_match > 0.5).float()
        bg = torch.zeros_like(oh)
        bg[..., 0] = 1.0
        result = oh * mask.unsqueeze(-1) + bg * (1 - mask.unsqueeze(-1))
        return result


class Tiling(GridPrimitive):
    name = "tiling"
    n_params = 2

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        tile_h = params[:, 0].round().long().clamp(1, 5)
        tile_w = params[:, 1].round().long().clamp(1, 5)
        results = []
        max_h, max_w = 0, 0
        for b in range(B):
            th = int(tile_h[b].item())
            tw = int(tile_w[b].item())
            tiled = oh[b].repeat(th, tw, 1)
            results.append(tiled)
            max_h = max(max_h, tiled.shape[0])
            max_w = max(max_w, tiled.shape[1])
        padded = torch.zeros(B, max_h, max_w, C, device=oh.device, dtype=oh.dtype)
        for b, t in enumerate(results):
            padded[b, :t.shape[0], :t.shape[1]] = t
        return padded


class PatternSymmetry(GridPrimitive):
    name = "pattern_symmetry"
    n_params = 0

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        result = oh.clone()
        bg_mask = (oh.argmax(dim=-1) == 0)

        flipped_h = oh.flip(2)
        flipped_v = oh.flip(1)
        flipped_both = oh.flip(1).flip(2)

        avg_sym = (oh + flipped_h + flipped_v + flipped_both) / 4.0
        sym_fill = avg_sym.argmax(dim=-1)
        sym_oh = F.one_hot(sym_fill, NUM_COLORS).float()
        result[bg_mask] = sym_oh[bg_mask]
        return result


class ExtractObject(GridPrimitive):
    name = "extract_object"
    n_params = 1

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        target_logits = params[:, :NUM_COLORS]
        target_attn = F.softmax(target_logits, dim=-1)
        results = []
        max_h, max_w = 1, 1
        for b in range(B):
            color_ids = oh[b].argmax(dim=-1)
            target_color = target_attn[b].argmax().item()
            mask = (color_ids == target_color)
            rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
            cols = mask.any(dim=0).nonzero(as_tuple=True)[0]
            if len(rows) == 0 or len(cols) == 0:
                results.append(oh[b:b+1, :1, :1])
                continue
            r0, r1 = int(rows[0].item()), int(rows[-1].item()) + 1
            c0, c1 = int(cols[0].item()), int(cols[-1].item()) + 1
            cropped = oh[b, r0:r1, c0:c1]
            results.append(cropped.unsqueeze(0))
            max_h = max(max_h, r1 - r0)
            max_w = max(max_w, c1 - c0)
        padded = torch.zeros(B, max_h, max_w, C, device=oh.device, dtype=oh.dtype)
        for b, crop in enumerate(results):
            h, w = crop.shape[1], crop.shape[2]
            padded[b, :h, :w] = crop[0]
        return padded


class FillRectangle(GridPrimitive):
    name = "fill_rectangle"
    n_params = 6

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        r0 = params[:, 0].round().long().clamp(0, H - 1)
        c0 = params[:, 1].round().long().clamp(0, W - 1)
        r1 = params[:, 2].round().long().clamp(1, H)
        c1 = params[:, 3].round().long().clamp(1, W)
        color_logits = params[:, 4:4 + NUM_COLORS]
        color_attn = F.softmax(color_logits, dim=-1)
        result = oh.clone()
        for b in range(B):
            ri0, ci0 = int(r0[b].item()), int(c0[b].item())
            ri1, ci1 = int(r1[b].item()), int(c1[b].item())
            ri1 = max(ri1, ri0 + 1)
            ci1 = max(ci1, ci0 + 1)
            fill = color_attn[b].unsqueeze(0).unsqueeze(0).expand(ri1 - ri0, ci1 - ci0, C)
            result[b, ri0:ri1, ci0:ci1] = fill
        return result


class CopyRegion(GridPrimitive):
    name = "copy_region"
    n_params = 4

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        sr = params[:, 0].round().long().clamp(0, H - 1)
        sc = params[:, 1].round().long().clamp(0, W - 1)
        dr = params[:, 2].round().long().clamp(0, H - 1)
        dc = params[:, 3].round().long().clamp(0, W - 1)
        result = oh.clone()
        for b in range(B):
            sri, sci = int(sr[b].item()), int(sc[b].item())
            dri, dci = int(dr[b].item()), int(dc[b].item())
            copy_h = min(H - sri, H - dri)
            copy_w = min(W - sci, W - dci)
            if copy_h > 0 and copy_w > 0:
                region = oh[b, sri:sri + copy_h, sci:sci + copy_w].clone()
                result[b, dri:dri + copy_h, dci:dci + copy_w] = region
        return result


class GridSplit(GridPrimitive):
    name = "grid_split"
    n_params = 1

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        sep_logits = params[:, :NUM_COLORS]
        sep_attn = F.softmax(sep_logits, dim=-1)
        results = []
        max_h, max_w = 1, 1
        for b in range(B):
            color_ids = oh[b].argmax(dim=-1)
            sep_color = sep_attn[b].argmax().item()
            sep_rows = (color_ids == sep_color).all(dim=1)
            sep_indices = sep_rows.nonzero(as_tuple=True)[0]
            if len(sep_indices) > 0:
                end_r = int(sep_indices[0].item())
                if end_r == 0:
                    end_r = int(sep_indices[-1].item()) + 1 if len(sep_indices) < H else 1
                    start_r = int(sep_indices[0].item()) + 1
                    sub = oh[b, start_r:end_r]
                else:
                    sub = oh[b, :end_r]
            else:
                sub = oh[b]
            results.append(sub)
            max_h = max(max_h, sub.shape[0])
            max_w = max(max_w, sub.shape[1])
        padded = torch.zeros(B, max_h, max_w, C, device=oh.device, dtype=oh.dtype)
        for b, s in enumerate(results):
            padded[b, :s.shape[0], :s.shape[1]] = s
        return padded


class DrawLine(GridPrimitive):
    name = "draw_line"
    n_params = 5

    def forward(self, grid: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        oh = _to_onehot(grid)
        B, H, W, C = oh.shape
        if params is None:
            return oh
        r0 = params[:, 0].round().long().clamp(0, H - 1)
        c0 = params[:, 1].round().long().clamp(0, W - 1)
        r1 = params[:, 2].round().long().clamp(0, H - 1)
        c1 = params[:, 3].round().long().clamp(0, W - 1)
        color_logits = params[:, 4:4 + NUM_COLORS]
        color_attn = F.softmax(color_logits, dim=-1)
        result = oh.clone()
        for b in range(B):
            ri0, ci0 = int(r0[b].item()), int(c0[b].item())
            ri1, ci1 = int(r1[b].item()), int(c1[b].item())
            color_oh = color_attn[b]
            dr = abs(ri1 - ri0)
            dc = abs(ci1 - ci0)
            sr = 1 if ri0 < ri1 else -1
            sc = 1 if ci0 < ci1 else -1
            err = dr - dc
            cr, cc = ri0, ci0
            for _ in range(dr + dc + 1):
                if 0 <= cr < H and 0 <= cc < W:
                    result[b, cr, cc] = color_oh
                if cr == ri1 and cc == ci1:
                    break
                e2 = 2 * err
                if e2 > -dc:
                    err -= dc
                    cr += sr
                if e2 < dr:
                    err += dr
                    cc += sc
        return result


ALL_PRIMITIVES: list[type[GridPrimitive]] = [
    ColorSubstitution,
    Rotation90,
    Rotation180,
    Rotation270,
    ReflectionH,
    ReflectionV,
    Translation,
    Crop,
    Scale,
    FloodFill,
    ConnectedComponents,
    BorderExtraction,
    GravityDrop,
    MaskApply,
    Tiling,
    PatternSymmetry,
    ExtractObject,
    FillRectangle,
    CopyRegion,
    GridSplit,
    DrawLine,
]

PRIMITIVE_NAMES = [cls.name for cls in ALL_PRIMITIVES]
NUM_PRIMITIVES = len(ALL_PRIMITIVES)
MAX_PARAM_DIM = 2 * NUM_COLORS


def build_primitive_library() -> nn.ModuleList:
    primitives = nn.ModuleList([cls() for cls in ALL_PRIMITIVES])
    for p in primitives:
        p.requires_grad_(False)
        p.eval()
    return primitives
