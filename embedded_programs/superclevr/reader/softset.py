"""The FSC-147 object counter: learned slots over a frozen VLM read, and the compiled sum.

There are no given candidates in a natural image, so ``M`` learned query slots cross-attend the
frozen VLM's image tokens (a DETR-style decoder) and each slot emits an occupancy logit and a
predicted centre. The tool is a sum over slots. Called two ways on the same slots:

  * weighted — ``sum_i sigma(occ_i)``: every slot contributes its probability of holding an object;
  * commit   — ``sum_i [sigma(occ_i) > 0.5]``: each slot is first decided, then counted.

Both are :func:`count_from_occupancy`. Supervision is either the public dot annotations (object
centres, Hungarian-matched to slots) or the count alone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 2560                                                          # Gemma-4-E4B hidden size


class SlotDecoderLayer(nn.Module):
    """One DETR decoder layer: slot self-attention, cross-attention to the image tokens, FFN."""

    def __init__(self, dim: int, hidden: int, n_heads: int):
        super().__init__()
        self.sa = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ca = nn.MultiheadAttention(dim, n_heads, kdim=hidden, vdim=hidden, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        h = self.n1(q); q = q + self.sa(h, h, h, need_weights=False)[0]
        h = self.n2(q); q = q + self.ca(h, kv, kv, key_padding_mask=key_pad, need_weights=False)[0]
        h = self.n3(q); q = q + self.ffn(h)
        return q


class SoftSetReader(nn.Module):
    """M learned slots -> per-slot (occupancy logit, centre xy). Only this head trains."""

    def __init__(self, *, n_slots: int = 256, hidden: int = HIDDEN, dim: int = 256, n_heads: int = 8,
                 n_layers: int = 3):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.kv_norm = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList([SlotDecoderLayer(dim, hidden, n_heads) for _ in range(n_layers)])
        self.occ = nn.Linear(dim, 1)
        self.center = nn.Linear(dim, 2)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``hidden`` ``[B, T, H]``, ``mask`` ``[B, T]`` (1 = real token) ->
        ``(occ_logits [B, M], centers [B, M, 2] in [0, 1])``."""
        kv = self.kv_norm(hidden)
        key_pad = mask < 0.5
        q = self.query.unsqueeze(0).expand(hidden.shape[0], -1, -1)
        for layer in self.layers:
            q = layer(q, kv, key_pad)
        return self.occ(q).squeeze(-1), torch.sigmoid(self.center(q))


def count_from_occupancy(occ_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The tool, called both ways on the same slots: ``(weighted [B], commit [B])``."""
    p = torch.sigmoid(occ_logits)
    return p.sum(-1), (p > 0.5).to(p.dtype).sum(-1)


def count_loss(occ: torch.Tensor, gold_counts: torch.Tensor, *, commit: bool) -> torch.Tensor:
    """Answer-only supervision through the sum. ``commit=True`` thresholds each slot in the forward
    pass (straight-through backward), so the loss sees the committed count."""
    p = torch.sigmoid(occ)
    if commit:
        p = (p > 0.5).to(p.dtype) + p - p.detach()
    return F.smooth_l1_loss(p.sum(-1), gold_counts.to(p.dtype))


def hungarian_set_loss(occ: torch.Tensor, center: torch.Tensor, gold_centers: torch.Tensor,
                       gold_counts: torch.Tensor, *, w_center: float = 5.0, count_coef: float = 0.05
                       ) -> tuple[torch.Tensor, dict]:
    """Object-level supervision: match the ``k`` gold dots to slots (centre L1 minus occupancy
    log-prob), matched slots get occupancy 1 and a centre regression, the rest occupancy 0, plus a
    light MSE tying the weighted count to ``k``."""
    from scipy.optimize import linear_sum_assignment

    B, M = occ.shape
    p = torch.sigmoid(occ)
    occ_loss = center_loss = count_l = occ.new_zeros(())
    n_matched = 0
    for b in range(B):
        k = min(int(gold_counts[b].item()), M)
        tgt = occ.new_zeros(M)
        if k > 0:
            g = gold_centers[b, :k]
            cost = w_center * torch.cdist(center[b], g, p=1) - torch.log(p[b] + 1e-6).unsqueeze(1)
            row, col = linear_sum_assignment(cost.detach().float().cpu().numpy())
            row_t = torch.as_tensor(row, device=occ.device)
            tgt[row_t] = 1.0
            center_loss = center_loss + F.l1_loss(center[b][row_t], g[col], reduction="sum")
            n_matched += len(row)
        occ_loss = occ_loss + F.binary_cross_entropy_with_logits(occ[b], tgt, reduction="mean")
        count_l = count_l + (p[b].sum() - float(k)) ** 2
    occ_loss, center_loss, count_l = occ_loss / B, center_loss / max(n_matched, 1), count_l / B
    loss = occ_loss + center_loss + count_coef * count_l
    return loss, {"occ": occ_loss.item(), "center": center_loss.item(), "count": count_l.item()}


__all__ = ["SlotDecoderLayer", "SoftSetReader", "count_from_occupancy", "count_loss", "hungarian_set_loss", "HIDDEN"]
