import numpy as np
import pytest

from embedded_programs.compiled_models.kinematics.kinematics import (
    LoopedKinematicTransformer,
    kinematics_ground_truth,
    OUT_V1, OUT_DX1, OUT_V1SQ, OUT_V2, OUT_DX2, OUT_DX_TOTAL,
    K_V1, K_DX1,
    D_MODEL,
    INPUT_DIMS,
)


def _run(transformer, v0, a1, t1, a2=0, t2=0):
    x_final, iters = transformer.forward(v0, a1, t1, a2, t2)
    gt = kinematics_ground_truth(v0, a1, t1, a2, t2)
    return x_final, gt, iters


class TestSinglePhase:
    def test_basic(self, kinematics_transformer):
        x, gt, _ = _run(kinematics_transformer, v0=10, a1=2, t1=5)
        assert x[OUT_V1] == pytest.approx(gt["v1"], abs=1e-6)
        assert x[OUT_DX1] == pytest.approx(gt["dx1"], abs=1e-6)
        assert x[OUT_V1SQ] == pytest.approx(gt["v1_sq"], abs=1e-6)

    def test_expected_values(self, kinematics_transformer):
        x, _, _ = _run(kinematics_transformer, v0=10, a1=2, t1=5)
        assert x[OUT_V1] == pytest.approx(20.0, abs=1e-6)
        assert x[OUT_DX1] == pytest.approx(75.0, abs=1e-6)
        assert x[OUT_V1SQ] == pytest.approx(400.0, abs=1e-6)


class TestTwoPhase:
    def test_chaining(self, kinematics_transformer):
        x, gt, _ = _run(kinematics_transformer, v0=0, a1=10, t1=3, a2=-5, t2=2)
        assert x[OUT_V1] == pytest.approx(gt["v1"], abs=1e-6)
        assert x[OUT_DX1] == pytest.approx(gt["dx1"], abs=1e-6)
        assert x[OUT_V2] == pytest.approx(gt["v2"], abs=1e-6)
        assert x[OUT_DX2] == pytest.approx(gt["dx2"], abs=1e-6)
        assert x[OUT_DX_TOTAL] == pytest.approx(gt["dx_total"], abs=1e-6)

    def test_dx_total_is_sum(self, kinematics_transformer):
        x, _, _ = _run(kinematics_transformer, v0=5, a1=3, t1=4, a2=-2, t2=3)
        assert x[OUT_DX_TOTAL] == pytest.approx(x[OUT_DX1] + x[OUT_DX2], abs=1e-6)


class TestEdgeCases:
    def test_zero_inputs(self, kinematics_transformer):
        x, gt, _ = _run(kinematics_transformer, v0=0, a1=0, t1=0)
        for key in ["v1", "dx1", "v1_sq"]:
            assert gt[key] == 0.0

    def test_negative_acceleration(self, kinematics_transformer):
        x, gt, _ = _run(kinematics_transformer, v0=20, a1=-4, t1=5)
        assert x[OUT_V1] == pytest.approx(0.0, abs=1e-6)
        assert x[OUT_DX1] == pytest.approx(50.0, abs=1e-6)


class TestParametric:
    @pytest.mark.parametrize("v0,a1,t1,a2,t2", [
        (2.5, 1.5, 4.0, -0.5, 3.0),
        (100, 0.001, 10, 0, 0),
        (0, 9.8, 2, -9.8, 2),
        (15, -3, 5, 2, 4),
        (1, 1, 1, 1, 1),
    ])
    def test_matches_ground_truth(self, kinematics_transformer, v0, a1, t1, a2, t2):
        x, gt, _ = _run(kinematics_transformer, v0, a1, t1, a2, t2)
        assert x[OUT_V1] == pytest.approx(gt["v1"], abs=1e-6)
        assert x[OUT_DX1] == pytest.approx(gt["dx1"], abs=1e-6)
        assert x[OUT_V1SQ] == pytest.approx(gt["v1_sq"], abs=1e-6)
        if t2 != 0:
            assert x[OUT_V2] == pytest.approx(gt["v2"], abs=1e-6)
            assert x[OUT_DX2] == pytest.approx(gt["dx2"], abs=1e-6)
            assert x[OUT_DX_TOTAL] == pytest.approx(gt["dx_total"], abs=1e-6)


class TestIdentities:
    def test_v_squared_identity(self, kinematics_transformer):
        x, gt, _ = _run(kinematics_transformer, v0=10, a1=3, t1=4)
        v0 = 10
        v1_sq = x[OUT_V1SQ]
        expected = v0**2 + 2 * 3 * x[OUT_DX1]
        assert v1_sq == pytest.approx(expected, abs=1e-6)


class TestConvergence:
    def test_single_phase_converges(self, kinematics_transformer):
        _, _, iters = _run(kinematics_transformer, v0=10, a1=2, t1=5)
        assert iters <= 5

    def test_two_phase_converges(self, kinematics_transformer):
        _, _, iters = _run(kinematics_transformer, v0=0, a1=10, t1=3, a2=-5, t2=2)
        assert iters <= 7

    def test_within_max_iterations(self, kinematics_transformer):
        _, _, iters = _run(kinematics_transformer, v0=5, a1=3, t1=4, a2=-2, t2=3)
        assert iters < 10


class TestInputPreservation:
    def test_inputs_unchanged(self, kinematics_transformer):
        x, _, _ = _run(kinematics_transformer, v0=10, a1=2, t1=5)
        for d in INPUT_DIMS:
            original_val = [10, 2, 5, 0, 0][INPUT_DIMS.index(d)]
            assert x[d] == pytest.approx(original_val, abs=1e-10)
