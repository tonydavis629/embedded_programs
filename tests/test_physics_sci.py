"""Tests for scientific notation (mantissa+exponent) physics solver."""

import math
import random

import numpy as np
import pytest

from embedded_programs.compiled_models.physics.physics import (
    PhysicsSciProgram,
    physics_ground_truth_sci,
    SCI_EQ_INPUT_MAP,
    SCI_EQ_TYPES,
    EQ_V_UAT,
    EQ_FMA,
    EQ_PMV,
    EQ_WFD,
    EQ_PWT,
    EQ_QMCDT,
    EQ_QML,
    EQ_VIR,
    EQ_PVI,
    EQ_BUOYANCY,
    EQ_HYDROSTATIC,
    MAX_MANTISSA_DIGITS,
    MAX_EXPONENT_DIGITS,
    SCI_DIGITS_PER_GROUP,
    SCI_OUT_WIDTH,
)
from embedded_programs.data.physics import generate_params_sci


PROG = PhysicsSciProgram(max_iterations=10)


class TestSciGroundTruth:
    """Verify physics_ground_truth_sci produces correct (mantissa, exponent)."""

    def test_fma_basic(self):
        # 5e2 * 3e1 = 15e3
        m, e = physics_ground_truth_sci(EQ_FMA, [5, 3], [2, 1])
        assert m == 15
        assert e == 3

    def test_fma_negative_exponents(self):
        # 25e-1 * 4e-2 = 100e-3
        m, e = physics_ground_truth_sci(EQ_FMA, [25, 4], [-1, -2])
        assert m == 100
        assert e == -3

    def test_pmv(self):
        m, e = physics_ground_truth_sci(EQ_PMV, [10, 50], [0, 1])
        assert m == 500
        assert e == 1

    def test_wfd(self):
        m, e = physics_ground_truth_sci(EQ_WFD, [100, 5], [2, -1])
        assert m == 500
        assert e == 1

    def test_pwt_division(self):
        # 891e0 / 9e0 = 99e0
        m, e = physics_ground_truth_sci(EQ_PWT, [891, 9], [0, 0])
        assert m == 99
        assert e == 0

    def test_pwt_with_exponents(self):
        # 72e3 / 8e1 = 9e2
        m, e = physics_ground_truth_sci(EQ_PWT, [72, 8], [3, 1])
        assert m == 9
        assert e == 2

    def test_qmcdt(self):
        # 2e0 * 3e0 * 5e0 = 30e0
        m, e = physics_ground_truth_sci(EQ_QMCDT, [2, 3, 5], [0, 0, 0])
        assert m == 30
        assert e == 0

    def test_qml(self):
        m, e = physics_ground_truth_sci(EQ_QML, [10, 200], [1, 2])
        assert m == 2000
        assert e == 3

    def test_vir(self):
        m, e = physics_ground_truth_sci(EQ_VIR, [5, 20], [0, 0])
        assert m == 100
        assert e == 0

    def test_pvi(self):
        m, e = physics_ground_truth_sci(EQ_PVI, [12, 3], [1, -1])
        assert m == 36
        assert e == 0

    def test_buoyancy(self):
        # 10e2 * 5e-1 * 10e0 = 500e1
        m, e = physics_ground_truth_sci(EQ_BUOYANCY, [10, 5, 10], [2, -1, 0])
        assert m == 500
        assert e == 1

    def test_hydrostatic(self):
        m, e = physics_ground_truth_sci(EQ_HYDROSTATIC, [1000, 10, 5], [0, 0, 0])
        assert m == 50000
        assert e == 0

    def test_v_uat_additive(self):
        # 10e0 + 5e0 * 3e0 = 25e0
        m, e = physics_ground_truth_sci(EQ_V_UAT, [10, 5, 3], [0, 0, 0])
        assert m == 25
        assert e == 0

    def test_v_uat_with_exponent(self):
        # All same exponent: 10e2 + 5e2*3e2 — but additive assumes same exp
        # output mantissa = u + a*t = 10+5*3=25, output exponent = common = 2
        m, e = physics_ground_truth_sci(EQ_V_UAT, [10, 5, 3], [2, 2, 2])
        assert m == 25
        assert e == 2


class TestSciSolver:
    """Verify the compiled NumericalProgram solver matches ground truth."""

    @pytest.mark.parametrize("eq_type", SCI_EQ_TYPES)
    def test_solver_matches_ground_truth(self, eq_type):
        rng = random.Random(12345 + eq_type)
        for _ in range(20):
            params = generate_params_sci(rng, eq_type)
            expected_m = params["output_mantissa"]
            expected_e = params["output_exponent"]

            result_m, result_e = PROG.solve(
                eq_type, params["mantissas"], params["exponents"]
            )
            assert abs(result_m - expected_m) < max(1, abs(expected_m) * 0.01), (
                f"eq={eq_type}: mantissa {result_m} != {expected_m}"
            )
            assert result_e == expected_e, (
                f"eq={eq_type}: exponent {result_e} != {expected_e}"
            )


class TestGenerateParamsSci:
    """Verify generate_params_sci produces valid parameters."""

    @pytest.mark.parametrize("eq_type", SCI_EQ_TYPES)
    def test_generates_valid_params(self, eq_type):
        rng = random.Random(42 + eq_type)
        for _ in range(50):
            params = generate_params_sci(rng, eq_type)
            assert "mantissas" in params
            assert "exponents" in params
            assert "output_mantissa" in params
            assert "output_exponent" in params
            # Mantissas should be non-negative
            for m in params["mantissas"]:
                assert m >= 0
            # Output mantissa should match ground truth
            gt_m, gt_e = physics_ground_truth_sci(
                eq_type, params["mantissas"], params["exponents"]
            )
            assert params["output_mantissa"] == gt_m
            assert params["output_exponent"] == gt_e

    @pytest.mark.parametrize("eq_type", SCI_EQ_TYPES)
    def test_unsupported_raises(self, eq_type):
        # Verify all SCI_EQ_TYPES are actually supported
        rng = random.Random(99)
        params = generate_params_sci(rng, eq_type)
        assert params is not None

    def test_unsupported_equation_raises(self):
        from embedded_programs.compiled_models.physics.physics import EQ_THIN_LENS
        rng = random.Random(42)
        with pytest.raises(ValueError):
            generate_params_sci(rng, EQ_THIN_LENS)


class TestAdditiveSameExponent:
    """Verify additive equations enforce same-exponent constraint."""

    def test_v_uat_same_exponent(self):
        rng = random.Random(42)
        for _ in range(100):
            params = generate_params_sci(rng, EQ_V_UAT)
            exponents = params["exponents"]
            # All exponents must be the same
            assert exponents[0] == exponents[1] == exponents[2], (
                f"v=u+at exponents not same: {exponents}"
            )
            # Output exponent = common exponent
            assert params["output_exponent"] == exponents[0]


class TestMultiplicativeExponentSum:
    """Verify multiplicative equations produce correct exponent sums."""

    @pytest.mark.parametrize("eq_type", [EQ_FMA, EQ_PMV, EQ_WFD, EQ_QML, EQ_VIR, EQ_PVI])
    def test_two_input_exponent_sum(self, eq_type):
        rng = random.Random(42 + eq_type)
        for _ in range(50):
            params = generate_params_sci(rng, eq_type)
            expected_e = sum(params["exponents"])
            assert params["output_exponent"] == expected_e

    @pytest.mark.parametrize("eq_type", [EQ_QMCDT, EQ_BUOYANCY, EQ_HYDROSTATIC])
    def test_three_input_exponent_sum(self, eq_type):
        rng = random.Random(42 + eq_type)
        for _ in range(50):
            params = generate_params_sci(rng, eq_type)
            expected_e = sum(params["exponents"])
            assert params["output_exponent"] == expected_e

    def test_pwt_exponent_difference(self):
        rng = random.Random(42)
        for _ in range(50):
            params = generate_params_sci(rng, EQ_PWT)
            W_e, t_e = params["exponents"]
            assert params["output_exponent"] == W_e - t_e


class TestSciValueRange:
    """Verify the format covers real-world physics value ranges."""

    def test_small_values(self):
        # 0.001 = 1e-3
        m, e = physics_ground_truth_sci(EQ_FMA, [1, 1], [-3, 0])
        assert m == 1
        assert e == -3
        # Reconstructed: 1 * 10^-3 = 0.001

    def test_large_values(self):
        # 999e3 * 999e3 = 998001e6
        m, e = physics_ground_truth_sci(EQ_FMA, [999, 999], [3, 3])
        assert m == 998001
        assert e == 6
        # Reconstructed: 998001 * 10^6 ~ 10^12

    def test_mixed_scales(self):
        # 25e-1 (=2.5) * 980e-2 (=9.8) = 24500e-3 (=24.5)
        m, e = physics_ground_truth_sci(EQ_FMA, [25, 980], [-1, -2])
        assert m == 24500
        assert e == -3

    def test_atmospheric_pressure_scale(self):
        # rho=1013e2 (101300), g=10e0 (10), h=100e0 (100) = 1013000e2
        m, e = physics_ground_truth_sci(EQ_HYDROSTATIC, [1013, 10, 100], [2, 0, 0])
        assert m == 1013000
        assert e == 2


class TestBuildSampleSci:
    """Verify PhysicsDataEncoder.build_sample_sci produces correct samples."""

    @pytest.fixture
    def encoder(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        from embedded_programs.data.physics import PhysicsDataEncoder
        return PhysicsDataEncoder(tokenizer)

    @pytest.mark.parametrize("eq_type", SCI_EQ_TYPES)
    def test_builds_valid_sample(self, encoder, eq_type):
        rng = random.Random(42 + eq_type)
        sample = encoder.build_sample_sci(rng, eq_type=eq_type)

        assert sample["sci_format"] == 1
        assert sample["is_physics"] == 1
        assert sample["equation_type"] == eq_type
        assert len(sample["input_ids"]) == 256  # SEQ_LEN
        assert len(sample["input_positions"]) == 76  # SCI_INPUT_POS_SIZE
        assert len(sample["output_digits"]) == 19  # SCI_OUT_WIDTH

    @pytest.mark.parametrize("eq_type", SCI_EQ_TYPES)
    def test_role_labels_valid(self, encoder, eq_type):
        rng = random.Random(42 + eq_type)
        sample = encoder.build_sample_sci(rng, eq_type=eq_type)

        # Role labels should have non-zero entries for input/output tokens
        input_roles = [r for r in sample["input_role_labels"] if r > 0]
        output_roles = [r for r in sample["output_role_labels"] if r > 0]
        assert len(input_roles) > 0, "No input role labels"
        assert len(output_roles) > 0, "No output role labels"

    def test_100_samples_all_valid(self, encoder):
        """Integration: generate 100 sci samples, verify all have valid supervision."""
        rng = random.Random(12345)
        for i in range(100):
            eq_type = rng.choice(SCI_EQ_TYPES)
            sample = encoder.build_sample_sci(rng, eq_type=eq_type)
            # Basic sanity checks
            assert sample["sci_format"] == 1
            assert any(p >= 0 for p in sample["prediction_positions"])
            assert any(d >= 0 for d in sample["output_digits"])
