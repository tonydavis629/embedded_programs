"""A spatial bump must land on its annotated pixel in both scoring and rendering."""

import numpy as np
import torch

from embedded_programs.cub.grounding import _part_mass, parts_in_grid
from scripts.eval.cub_attention.attention_overlays import contrast_maps, upsample_contrast


def test_cell_center_keypoint_has_unit_gaussian_mass():
    # Off-diagonal on a non-square grid catches transposes and half-cell offsets.
    grid, size = (7, 4), (350, 200)
    col, row = 5, 1
    parts = torch.tensor([[[(col + .5) * 50, (row + .5) * 50, 1.]]])
    att = torch.zeros(1, 1, 28)
    att[0, 0, row * 7 + col] = 1
    mass = _part_mass(att, parts_in_grid(parts, size, grid), grid, 1.)
    torch.testing.assert_close(mass, torch.ones_like(mass))


def test_rendered_bump_keeps_row_major_cell_center():
    class BumpHead:
        def attention(self, hidden, mask):
            att = torch.zeros(1, 28, 28)
            att[0, 0, 1 * 7 + 5] = 1
            return att

    a = contrast_maps(BumpHead(), None, None, (7, 4))[0]
    up = upsample_contrast(a, (350, 200))
    ys, xs = np.where(up == up.max())
    assert abs((xs.mean() + .5) - 275) < 1
    assert abs((ys.mean() + .5) - 75) < 1
    assert up[125, 75] == 0
