from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arc.grid_primitives import (
    MAX_PARAM_DIM,
    NUM_PRIMITIVES,
)
from embedded_programs.constants import GPT2_DIM

MAX_COMPOSITION_STEPS = 4
SELECTOR_DIM = 256
N_CROSS_ATTN_HEADS = 4
SELECTOR_ITERS = 3


class CrossExampleAggregator(nn.Module):
    def __init__(self, hidden_dim: int = GPT2_DIM, out_dim: int = SELECTOR_DIM):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, out_dim)
        self.q_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.k_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.v_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.n_heads = N_CROSS_ATTN_HEADS
        self.head_dim = out_dim // N_CROSS_ATTN_HEADS
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self._init_weights()

    def _init_weights(self):
        for mod in (self.proj, self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def forward(
        self,
        example_descriptors: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, _ = example_descriptors.shape
        x = self.proj(example_descriptors)
        q = self.q_proj(x).reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, -1)
        out = self.out_proj(out)
        pooled = out.mean(dim=1)
        return self.norm(pooled)


class ARCProgramSelector(nn.Module):
    def __init__(
        self,
        hidden_dim: int = GPT2_DIM,
        selector_dim: int = SELECTOR_DIM,
        n_primitives: int = NUM_PRIMITIVES,
        max_steps: int = MAX_COMPOSITION_STEPS,
        param_dim: int = MAX_PARAM_DIM,
    ):
        super().__init__()
        self.n_primitives = n_primitives
        self.max_steps = max_steps
        self.param_dim = param_dim
        self.aggregator = CrossExampleAggregator(hidden_dim, selector_dim)
        self.step_heads = nn.ModuleList()
        for _ in range(max_steps):
            self.step_heads.append(nn.Sequential(
                nn.Linear(selector_dim, selector_dim),
                nn.ReLU(),
                nn.Linear(selector_dim, n_primitives + param_dim + 1),
            ))
        self._init_weights()

    def _init_weights(self):
        for head in self.step_heads:
            nn.init.xavier_uniform_(head[0].weight)
            nn.init.zeros_(head[0].bias)
            nn.init.zeros_(head[2].weight)
            nn.init.zeros_(head[2].bias)

    def forward(
        self,
        example_descriptors: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self.aggregator(example_descriptors, mask)

        all_prim_logits = []
        all_params = []
        all_step_gates = []

        for step_head in self.step_heads:
            out = step_head(pooled)
            prim_logits = out[:, :self.n_primitives]
            step_params = out[:, self.n_primitives:self.n_primitives + self.param_dim]
            step_gate = torch.sigmoid(out[:, -1])
            all_prim_logits.append(prim_logits)
            all_params.append(step_params)
            all_step_gates.append(step_gate)

        primitive_logits = torch.stack(all_prim_logits, dim=1)
        primitive_params = torch.stack(all_params, dim=1)
        step_mask = torch.stack(all_step_gates, dim=1)

        return primitive_logits, primitive_params, step_mask, pooled
