"""The part read head: an object's crop tokens -> a belief per part of its shape's universe.

Objects and their boxes come from the zero-shot listing; the head only has to say, for each
part name the shape owns, whether that part is inherited (the body's attributes) or colored and
with what color, material and size. One learned query per part name (plus the shape's
embedding) cross-attends the tokens inside the object's box, positioned relative to the box, so
"front left wheel" learns where to look on a car. Trained answer-only through the executor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from embedded_programs.superclevr.program.part_belief import PartSpace
from embedded_programs.superclevr.data.parts import _QUALIFIERS, part_role


class _PositionBiasedLayer(nn.Module):
    """Cross-attention whose logits add a learned bias per (part, shape, coarse box cell), then an
    FFN. The bias table is the direct route to "the front left wheel of a car sits low left",
    which dot-product attention otherwise has to discover through a long plateau."""

    def __init__(self, dim: int, n_heads: int, n_parts: int, n_shapes: int, grid: int):
        super().__init__()
        self.n_heads, self.grid = n_heads, grid
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.bias = nn.Parameter(torch.zeros(n_parts, n_shapes, grid * grid))
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, memory, pad, cells, shape):
        B, P, D = x.shape
        T = memory.shape[1]
        h = self.n1(x)
        q = self.q(h).view(B, P, self.n_heads, -1).transpose(1, 2)
        k = self.k(memory).view(B, T, self.n_heads, -1).transpose(1, 2)
        v = self.v(memory).view(B, T, self.n_heads, -1).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5                           # [B, nh, P, T]
        table = self.bias[:, shape]                                                     # [P, B, G*G]
        logits = logits + table.permute(1, 0, 2).gather(2, cells[:, None, :].expand(B, P, T))[:, None]
        logits = logits.masked_fill(pad[:, None, None, :], float("-inf"))
        att = logits.softmax(-1)
        x = x + self.o((att @ v).transpose(1, 2).reshape(B, P, D))
        return x + self.ffn(self.n2(x))


class PartReadHead(nn.Module):
    def __init__(self, part_space: PartSpace, *, hidden: int = 2560, dim: int = 256, n_heads: int = 8,
                 n_layers: int = 2, n_shapes: int | None = None, position_bias: bool = False, grid: int = 6,
                 inherited_bias: float = 2.0, factorized: bool = False):
        super().__init__()
        self.part_space = part_space
        n_parts = len(part_space.names)
        n_shapes = n_shapes or len(part_space.universe)
        self.in_norm = nn.LayerNorm(hidden)
        self.project = nn.Linear(hidden, dim)
        self.position = nn.Linear(4, dim)                                  # (x, y, 1-x, 1-y) inside the box
        # a part query = its role ("wheel") + its qualifiers ("front", "left") + a per-name residual
        # that starts at zero: answers name one part each, roles and sides are shared across names
        roles = sorted({part_role(n) for n in part_space.names})
        self.role_of = nn.Parameter(torch.tensor([roles.index(part_role(n)) for n in part_space.names]),
                                    requires_grad=False)
        qualifiers = torch.zeros(n_parts, len(_QUALIFIERS))
        for i, name in enumerate(part_space.names):
            for j, q in enumerate(_QUALIFIERS):
                qualifiers[i, j] = float(q in name.removesuffix("_s").split("_"))
        self.register_buffer("qualifiers", qualifiers)
        self.role = nn.Embedding(len(roles), dim)
        self.qualifier = nn.Linear(len(_QUALIFIERS), dim, bias=False)
        self.part = nn.Embedding(n_parts, dim)
        nn.init.zeros_(self.part.weight)
        self.shape = nn.Embedding(n_shapes, dim)
        self.position_bias, self.grid = position_bias, grid
        if position_bias:
            self.layers = nn.ModuleList([_PositionBiasedLayer(dim, n_heads, n_parts, n_shapes, grid)
                                         for _ in range(n_layers)])
        else:
            self.layers = nn.ModuleList([nn.TransformerDecoderLayer(dim, n_heads, 4 * dim, dropout=0.0,
                                                                    batch_first=True, norm_first=True)
                                         for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(dim)
        self.factorized = factorized
        if factorized:
            # state law = (1 - g) on inherited, g * prod_a p_a(value) on colored states: a color question
            # trains one 8-way law shared by every colored state instead of one of 32 joint states
            self.gate = nn.Linear(dim, 1)
            nn.init.constant_(self.gate.bias, -inherited_bias)
            self.attribute_out = nn.ModuleList([nn.Linear(dim, len(v)) for _, v in part_space.attributes])
            self.register_buffer("combo_values", torch.as_tensor(part_space.combos))    # [n_colored, A]
        else:
            self.out = nn.Linear(dim, part_space.n_states)
            nn.init.normal_(self.out.weight, std=0.01)
            bias = torch.zeros(part_space.n_states)
            bias[0] = inherited_bias                                       # most parts are inherited
            self.out.bias = nn.Parameter(bias)
        universe = torch.zeros(len(part_space.universe), n_parts, dtype=torch.bool)
        for s, (_, members) in enumerate(part_space.universe):
            universe[s, list(members)] = True
        self.register_buffer("universe", universe)

    def forward(self, tokens: Tensor, positions: Tensor, mask: Tensor, shape: Tensor) -> Tensor:
        """``tokens [B, T, H]`` crop tokens (padded), ``positions [B, T, 2]`` in box units,
        ``mask [B, T]`` (1 = real), ``shape [B]`` shape index -> ``[B, NPART, S]`` part laws.
        Parts outside the object's shape universe are set to inherited (ignored downstream)."""
        B = tokens.shape[0]
        if B == 0:
            # A scene can contribute no crops at all; attention rejects an empty batch.
            n_states = 1 + self.combo_values.shape[0] if self.factorized else self.out.out_features
            return tokens.new_zeros(0, self.part.num_embeddings, n_states)
        pos = torch.cat([positions, 1 - positions], -1)
        memory = self.project(self.in_norm(tokens.float())) + self.position(pos)
        part = self.role(self.role_of) + self.qualifier(self.qualifiers) + self.part.weight
        queries = part[None].expand(B, -1, -1) + self.shape(shape)[:, None]
        pad = mask < 0.5
        pad = pad & ~(pad.all(1, keepdim=True))                             # an empty crop attends to nothing real
        x = queries
        if self.position_bias:
            g = self.grid
            cells = (positions.clamp(0, 1 - 1e-6) * g).long()
            cells = cells[..., 1] * g + cells[..., 0]                        # coarse box cell per token
            for layer in self.layers:
                x = layer(x, memory, pad, cells, shape)
        else:
            for layer in self.layers:
                x = layer(x, memory, memory_key_padding_mask=pad)
        z = self.out_norm(x)
        if self.factorized:
            g = torch.sigmoid(self.gate(z))                                              # [B, P, 1]
            colored = g
            for a, layer in enumerate(self.attribute_out):
                colored = colored * layer(z).softmax(-1)[..., self.combo_values[:, a]]  # [B, P, n_colored]
            law = torch.cat([1 - g, colored], -1)
        else:
            law = self.out(z).softmax(-1)
        outside = ~self.universe[shape][..., None]
        inherited = torch.zeros_like(law)
        inherited[..., 0] = 1.0
        return torch.where(outside, inherited, law)


def gather_object_tokens(cache: dict, image_slots: list[tuple[int, int]], device, max_tokens: int = 160
                         ) -> tuple[Tensor, Tensor, Tensor]:
    """Pad the crop tokens of ``(image, slot)`` pairs from an ``object_tokens`` cache to
    ``(tokens [B, T, H], positions [B, T, 2], mask [B, T])``."""
    rows, pos_rows, lengths = [], [], []
    for image, slot in image_slots:
        start, end = cache["index"][image][slot]
        end = min(end, start + max_tokens)
        rows.append(cache["tokens"][start:end])
        pos_rows.append(cache["positions"][start:end])
        lengths.append(end - start)
    T = max(max(lengths), 1)
    H = cache["tokens"].shape[1]
    tokens = torch.zeros(len(rows), T, H, dtype=cache["tokens"].dtype)
    positions = torch.zeros(len(rows), T, 2)
    mask = torch.zeros(len(rows), T)
    for i, (row, pos, n) in enumerate(zip(rows, pos_rows, lengths)):
        tokens[i, :n], positions[i, :n], mask[i, :n] = row, pos, 1.0
    return tokens.to(device), positions.to(device), mask.to(device)


__all__ = ["PartReadHead", "gather_object_tokens"]
