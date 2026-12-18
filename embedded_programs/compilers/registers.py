"""Static-register layout helpers for fixed-shape compiled solvers.

The DPLL solver in `compiled_models/dpll/` and any future fixed-register
search procedure need a consistent way to lay out a residual stream
divided into header / assignment / summary banks. This module owns that
layout independently of any compiler frontend.
"""

from __future__ import annotations

import torch


def build_static_register_layout(
    *,
    n_max: int = 96,
    m_max: int = 64,
    k_max: int = 10,
    d_max: int = 96,
    summary_width: int = 10,
    header_width: int = 6,
) -> dict[str, torch.Tensor]:
    """Build frozen torch buffers for the static-register DPLL solver."""
    if min(n_max, m_max, k_max, d_max, summary_width, header_width) <= 0:
        raise ValueError("static register dimensions must all be positive")

    assignment_start = header_width
    summary_start = assignment_start + int(n_max)
    total_width = summary_start + int(summary_width)

    return {
        "variable_ids": torch.arange(1, int(n_max) + 1, dtype=torch.long),
        "clause_ids": torch.arange(int(m_max), dtype=torch.long),
        "literal_ids": torch.arange(int(k_max), dtype=torch.long),
        "stack_ids": torch.arange(int(d_max), dtype=torch.long),
        "summary_ids": torch.arange(int(summary_width), dtype=torch.long),
        "output_bank_offsets": torch.tensor(
            [
                0,  # sat logit
                1,  # unsat logit
                2,  # overflow logit
                3,  # sat flag
                4,  # unsat flag
                5,  # overflow flag
                assignment_start,
                summary_start,
                total_width,
            ],
            dtype=torch.long,
        ),
    }
