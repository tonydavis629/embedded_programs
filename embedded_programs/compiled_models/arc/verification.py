from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arc.grid_primitives import NUM_COLORS

V_DIM = 32


class VerificationScorer:
    @staticmethod
    @torch.no_grad()
    def score(
        primitive_logits: torch.Tensor,
        primitive_params: torch.Tensor,
        step_mask: torch.Tensor,
        train_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        primitive_library: nn.ModuleList,
        max_steps: int,
    ) -> torch.Tensor:
        device = primitive_logits.device
        n_pairs = len(train_pairs)
        if n_pairs == 0:
            return torch.zeros(1, V_DIM, device=device)

        per_pair_cell_acc = []
        per_pair_shape_match = []
        per_pair_exact = []
        per_pair_color_dist = []

        hard_indices = primitive_logits[0].argmax(dim=-1)

        for inp_oh, target_oh in train_pairs:
            grid = inp_oh.unsqueeze(0) if inp_oh.dim() == 3 else inp_oh

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                for step in range(min(max_steps, primitive_logits.shape[1])):
                    gate = step_mask[0, step].item()
                    if gate < 0.5:
                        continue
                    prim_idx = int(hard_indices[step].item())
                    params = primitive_params[0, step].unsqueeze(0)
                    grid = primitive_library[prim_idx](grid, params)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            pred = grid[0]
            target = target_oh if target_oh.dim() == 3 else target_oh[0]

            pred_colors = pred.argmax(dim=-1)
            target_colors = target.argmax(dim=-1) if target.dim() == 3 else target

            pH, pW = pred_colors.shape
            tH, tW = target_colors.shape
            mH, mW = min(pH, tH), min(pW, tW)

            shape_match = float(pH == tH and pW == tW)
            per_pair_shape_match.append(shape_match)

            if mH > 0 and mW > 0:
                match = (pred_colors[:mH, :mW] == target_colors[:mH, :mW]).float()
                total_cells = tH * tW
                correct_cells = match.sum().item()
                extra_cells = max(0, pH * pW - mH * mW)
                cell_acc = correct_cells / max(total_cells + extra_cells, 1)
            else:
                cell_acc = 0.0
            per_pair_cell_acc.append(cell_acc)

            exact = float(shape_match and cell_acc == 1.0)
            per_pair_exact.append(exact)

            pred_hist = torch.zeros(NUM_COLORS, device=device)
            target_hist = torch.zeros(NUM_COLORS, device=device)
            for c in range(NUM_COLORS):
                pred_hist[c] = (pred_colors == c).float().sum()
                target_hist[c] = (target_colors == c).float().sum()
            pred_hist = pred_hist / max(pred_hist.sum().item(), 1)
            target_hist = target_hist / max(target_hist.sum().item(), 1)
            color_dist = (pred_hist - target_hist).abs().sum().item()
            per_pair_color_dist.append(color_dist)

        features = torch.zeros(1, V_DIM, device=device)

        for i in range(min(n_pairs, 6)):
            base = i * 4
            if base + 3 < V_DIM:
                features[0, base] = per_pair_cell_acc[i]
                features[0, base + 1] = per_pair_shape_match[i]
                features[0, base + 2] = per_pair_exact[i]
                features[0, base + 3] = per_pair_color_dist[i]

        features[0, 24] = sum(per_pair_cell_acc) / n_pairs
        features[0, 25] = min(per_pair_cell_acc)
        features[0, 26] = sum(per_pair_exact)
        features[0, 27] = float(all(e == 1.0 for e in per_pair_exact))
        features[0, 28] = sum(per_pair_shape_match) / n_pairs
        features[0, 29] = sum(per_pair_color_dist) / n_pairs
        features[0, 30] = float(n_pairs)
        features[0, 31] = max(per_pair_cell_acc)

        return features


class VerificationProxy(nn.Module):
    def __init__(
        self,
        pooled_dim: int = 256,
        v_dim: int = V_DIM,
        n_primitives: int = 21,
        max_steps: int = 4,
    ):
        super().__init__()
        self.n_primitives = n_primitives
        self.max_steps = max_steps
        self.net = nn.Sequential(
            nn.Linear(pooled_dim + v_dim, 256),
            nn.ReLU(),
            nn.Linear(256, n_primitives * max_steps),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(
        self,
        pooled: torch.Tensor,
        verification_features: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([pooled, verification_features], dim=-1)
        out = self.net(x)
        return out.view(-1, self.max_steps, self.n_primitives)
