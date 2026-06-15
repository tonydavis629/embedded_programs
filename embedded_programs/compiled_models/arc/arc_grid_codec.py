from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arc.grid_primitives import MAX_GRID_DIM, NUM_COLORS
from embedded_programs.constants import GPT2_DIM


class ARCGridEncoder(nn.Module):
    def __init__(self, hidden_dim: int = GPT2_DIM, n_colors: int = NUM_COLORS):
        super().__init__()
        self.n_colors = n_colors
        self.color_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_colors),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.color_classifier[0].weight)
        nn.init.zeros_(self.color_classifier[0].bias)
        nn.init.zeros_(self.color_classifier[2].weight)
        nn.init.zeros_(self.color_classifier[2].bias)

    def classify_colors(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.color_classifier(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_positions: list[int],
        grid_coords: list[tuple[int, int]],
        H: int,
        W: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not grid_positions:
            dummy = torch.zeros(1, H, W, self.n_colors, device=hidden_states.device)
            dummy[..., 0] = 1.0
            return dummy, torch.zeros(0, self.n_colors, device=hidden_states.device)

        cell_hidden = hidden_states[grid_positions]
        color_logits = self.color_classifier(cell_hidden)

        probs = F.softmax(color_logits, dim=-1)
        hard = F.one_hot(probs.argmax(dim=-1), self.n_colors).float()
        probs_st = hard + probs - probs.detach()

        grid = torch.zeros(H, W, self.n_colors, device=hidden_states.device)
        for i, (r, c) in enumerate(grid_coords):
            if r < H and c < W:
                grid[r, c] = probs_st[i]

        return grid.unsqueeze(0), color_logits


class ARCGridDecoder(nn.Module):
    def __init__(self, hidden_dim: int = GPT2_DIM, n_colors: int = NUM_COLORS):
        super().__init__()
        self.n_colors = n_colors
        self.color_to_hidden = nn.Linear(n_colors, hidden_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("logit_boost", torch.tensor(20.0))
        nn.init.normal_(self.color_to_hidden.weight, mean=0.0, std=0.02)

    def forward(
        self,
        output_grid: torch.Tensor,
    ) -> torch.Tensor:
        return output_grid.argmax(dim=-1)

    def boost_logits(
        self,
        logits: torch.Tensor,
        predicted_grid: torch.Tensor,
        answer_positions: list[int],
        color_token_ids: list[int],
        batch_idx: int = 0,
    ) -> torch.Tensor:
        pred_colors = predicted_grid.argmax(dim=-1).reshape(-1)
        seq_len = logits.shape[1]
        n_cells = min(len(answer_positions), len(pred_colors))
        for i in range(n_cells):
            pos = answer_positions[i]
            if pos < seq_len:
                color = int(pred_colors[i].item())
                tid = color_token_ids[color]
                logits[batch_idx, pos, tid] = logits[batch_idx, pos, tid] + self.logit_boost
        return logits

    def decoder_supervision_loss(
        self,
        predicted_grid: torch.Tensor,
        target_grid: torch.Tensor,
    ) -> torch.Tensor:
        pred_flat = predicted_grid.reshape(-1, self.n_colors)
        target_flat = target_grid.reshape(-1).long()
        return F.cross_entropy(pred_flat, target_flat)
