import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
import pytest

from embedded_programs.compiled_models.arc.grid_primitives import (
    NUM_COLORS,
    BorderExtraction,
    ColorSubstitution,
    ConnectedComponents,
    Crop,
    FloodFill,
    GravityDrop,
    MaskApply,
    PatternSymmetry,
    ReflectionH,
    ReflectionV,
    Rotation90,
    Rotation180,
    Rotation270,
    Scale,
    Tiling,
    Translation,
    build_primitive_library,
    _to_onehot,
    _from_onehot,
)


def _make_grid(grid_2d: list[list[int]]) -> torch.Tensor:
    return torch.tensor(grid_2d, dtype=torch.long).unsqueeze(0)


class TestColorSubstitution:
    def test_basic_substitution(self):
        grid = _make_grid([[1, 2, 1], [3, 1, 2]])
        params = torch.zeros(1, 20)
        params[0, 1] = 10.0
        params[0, 10 + 5] = 10.0
        prim = ColorSubstitution()
        result = prim(grid, params)
        result_colors = _from_onehot(result)
        assert result_colors[0, 0, 0].item() == 5
        assert result_colors[0, 0, 1].item() == 2
        assert result_colors[0, 1, 1].item() == 5

    def test_no_params(self):
        grid = _make_grid([[1, 2], [3, 4]])
        prim = ColorSubstitution()
        result = prim(grid, None)
        result_colors = _from_onehot(result)
        assert torch.equal(result_colors.squeeze(0), torch.tensor([[1, 2], [3, 4]]))


class TestRotation90:
    def test_square(self):
        grid = _make_grid([[1, 2], [3, 4]])
        prim = Rotation90()
        result = _from_onehot(prim(grid))
        expected = torch.rot90(torch.tensor([[1, 2], [3, 4]]).unsqueeze(-1).float(), k=1, dims=[0, 1]).squeeze(-1).long()
        assert result.shape[1] == 2
        assert result.shape[2] == 2

    def test_rectangular(self):
        grid = _make_grid([[1, 2, 3], [4, 5, 6]])
        prim = Rotation90()
        result = _from_onehot(prim(grid))
        assert result.shape[1] == 3
        assert result.shape[2] == 2


class TestRotation180:
    def test_basic(self):
        grid = _make_grid([[1, 2], [3, 4]])
        prim = Rotation180()
        result = _from_onehot(prim(grid))
        assert result[0, 0, 0].item() == 4
        assert result[0, 0, 1].item() == 3
        assert result[0, 1, 0].item() == 2
        assert result[0, 1, 1].item() == 1


class TestRotation270:
    def test_basic(self):
        grid = _make_grid([[1, 2], [3, 4]])
        prim = Rotation270()
        result = _from_onehot(prim(grid))
        assert result.shape[1] == 2
        assert result.shape[2] == 2


class TestReflectionH:
    def test_basic(self):
        grid = _make_grid([[1, 2, 3], [4, 5, 6]])
        prim = ReflectionH()
        result = _from_onehot(prim(grid))
        assert result[0, 0, 0].item() == 3
        assert result[0, 0, 2].item() == 1
        assert result[0, 1, 0].item() == 6
        assert result[0, 1, 2].item() == 4


class TestReflectionV:
    def test_basic(self):
        grid = _make_grid([[1, 2], [3, 4]])
        prim = ReflectionV()
        result = _from_onehot(prim(grid))
        assert result[0, 0, 0].item() == 3
        assert result[0, 0, 1].item() == 4
        assert result[0, 1, 0].item() == 1
        assert result[0, 1, 1].item() == 2


class TestTranslation:
    def test_shift_right(self):
        grid = _make_grid([[1, 2, 3], [4, 5, 6]])
        params = torch.tensor([[0.0, 1.0]])
        prim = Translation()
        result = _from_onehot(prim(grid, params))
        assert result[0, 0, 0].item() == 0
        assert result[0, 0, 1].item() == 1
        assert result[0, 0, 2].item() == 2

    def test_shift_down(self):
        grid = _make_grid([[1, 2], [3, 4]])
        params = torch.tensor([[1.0, 0.0]])
        prim = Translation()
        result = _from_onehot(prim(grid, params))
        assert result[0, 0, 0].item() == 0
        assert result[0, 1, 0].item() == 1


class TestCrop:
    def test_basic_crop(self):
        grid = _make_grid([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        params = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        prim = Crop()
        result = _from_onehot(prim(grid, params))
        assert result[0, 0, 0].item() == 1
        assert result[0, 0, 1].item() == 2
        assert result[0, 1, 0].item() == 4
        assert result[0, 1, 1].item() == 5


class TestScale:
    def test_2x(self):
        grid = _make_grid([[1, 2], [3, 4]])
        params = torch.tensor([[2.0]])
        prim = Scale()
        result = _from_onehot(prim(grid, params))
        assert result.shape[1] == 4
        assert result.shape[2] == 4
        assert result[0, 0, 0].item() == 1
        assert result[0, 0, 1].item() == 1
        assert result[0, 1, 0].item() == 1


class TestBorderExtraction:
    def test_uniform_grid(self):
        grid = _make_grid([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
        prim = BorderExtraction()
        result = _from_onehot(prim(grid))
        for r in range(3):
            for c in range(3):
                assert result[0, r, c].item() == 0

    def test_border_detected(self):
        grid = _make_grid([[1, 1, 1], [1, 2, 1], [1, 1, 1]])
        prim = BorderExtraction()
        result = _from_onehot(prim(grid))
        assert result[0, 1, 1].item() == 2


class TestGravityDrop:
    def test_basic_drop(self):
        grid = _make_grid([[1, 0, 0], [0, 2, 0], [0, 0, 3]])
        prim = GravityDrop()
        result = _from_onehot(prim(grid))
        assert result[0, 2, 0].item() == 1
        assert result[0, 2, 1].item() == 2
        assert result[0, 2, 2].item() == 3

    def test_stacking(self):
        grid = _make_grid([[1, 0], [2, 0], [0, 3]])
        prim = GravityDrop()
        result = _from_onehot(prim(grid))
        assert result[0, 1, 0].item() == 1
        assert result[0, 2, 0].item() == 2
        assert result[0, 2, 1].item() == 3


class TestFloodFill:
    def test_basic_fill(self):
        grid = _make_grid([[1, 1, 0], [1, 0, 0], [0, 0, 2]])
        params = torch.zeros(1, 20)
        params[0, 5] = 10.0
        params[0, 10 + 1] = 10.0
        prim = FloodFill()
        result = _from_onehot(prim(grid, params))
        assert result[0, 0, 0].item() == 5
        assert result[0, 0, 1].item() == 5
        assert result[0, 1, 0].item() == 5


class TestConnectedComponents:
    def test_two_components(self):
        grid = _make_grid([[1, 0, 2], [1, 0, 2], [0, 0, 0]])
        prim = ConnectedComponents()
        result = _from_onehot(prim(grid))
        assert result[0, 0, 0].item() == result[0, 1, 0].item()
        assert result[0, 0, 2].item() == result[0, 1, 2].item()


class TestTiling:
    def test_2x2(self):
        grid = _make_grid([[1, 2], [3, 4]])
        params = torch.tensor([[2.0, 2.0]])
        prim = Tiling()
        result = _from_onehot(prim(grid, params))
        assert result.shape[1] == 4
        assert result.shape[2] == 4
        assert result[0, 0, 0].item() == 1
        assert result[0, 0, 2].item() == 1
        assert result[0, 2, 0].item() == 1


class TestBuildPrimitiveLibrary:
    def test_build(self):
        lib = build_primitive_library()
        assert len(lib) > 0
        for prim in lib:
            for p in prim.parameters():
                assert not p.requires_grad


class TestOnehot:
    def test_roundtrip(self):
        grid = torch.tensor([[[0, 1, 2], [3, 4, 5]]], dtype=torch.long)
        oh = _to_onehot(grid)
        back = _from_onehot(oh)
        assert torch.equal(grid, back)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
