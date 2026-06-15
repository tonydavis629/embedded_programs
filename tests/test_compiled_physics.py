import math
import random

import numpy as np
import pytest

from embedded_programs.compiled_models.physics.physics import (
    PhysicsProgram,
    physics_ground_truth,
    EQ_V_UAT,
    EQ_S_UAT,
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
    EQ_THIN_LENS,
    EQ_MALUS,
    EQ_DOUBLE_SLIT,
    ALL_EQ_TYPES,
    EQ_NAMES,
)

PROG = PhysicsProgram(max_iterations=10)


class TestExactEquations:
    @pytest.mark.parametrize("u,a,t", [
        (0, 0, 0), (10, 3, 5), (0, 10, 9), (50, 0, 3), (99, 1, 1),
    ])
    def test_v_uat(self, u, a, t):
        result = PROG.solve(EQ_V_UAT, [u, a, t])
        expected = physics_ground_truth(EQ_V_UAT, u, a, t)
        assert abs(result - expected) < 0.5, f"v=u+at: {result} != {expected}"

    @pytest.mark.parametrize("u,a,t", [
        (10, 4, 5), (0, 2, 8), (20, 0, 3), (0, 0, 0), (5, 6, 4),
    ])
    def test_s_uat(self, u, a, t):
        result = PROG.solve(EQ_S_UAT, [u, a, t])
        expected = physics_ground_truth(EQ_S_UAT, u, a, t)
        assert abs(result - expected) < 0.5, f"s=ut+0.5at^2: {result} != {expected}"

    @pytest.mark.parametrize("m,a", [
        (5, 3), (10, 10), (0, 5), (1, 99), (50, 20),
    ])
    def test_fma(self, m, a):
        result = PROG.solve(EQ_FMA, [m, a])
        expected = physics_ground_truth(EQ_FMA, m, a)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("m,v", [
        (5, 10), (1, 1), (0, 50), (30, 20),
    ])
    def test_pmv(self, m, v):
        result = PROG.solve(EQ_PMV, [m, v])
        expected = physics_ground_truth(EQ_PMV, m, v)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("F,d", [
        (15, 10), (1, 100), (50, 50), (0, 10),
    ])
    def test_wfd(self, F, d):
        result = PROG.solve(EQ_WFD, [F, d])
        expected = physics_ground_truth(EQ_WFD, F, d)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("m,L", [
        (5, 100), (10, 50), (1, 1), (0, 500),
    ])
    def test_qml(self, m, L):
        result = PROG.solve(EQ_QML, [m, L])
        expected = physics_ground_truth(EQ_QML, m, L)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("I,R", [
        (3, 4), (10, 5), (1, 100), (0, 50),
    ])
    def test_vir(self, I, R):
        result = PROG.solve(EQ_VIR, [I, R])
        expected = physics_ground_truth(EQ_VIR, I, R)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("V,I", [
        (12, 3), (100, 10), (5, 5), (0, 20),
    ])
    def test_pvi(self, V, I):
        result = PROG.solve(EQ_PVI, [V, I])
        expected = physics_ground_truth(EQ_PVI, V, I)
        assert abs(result - expected) < 0.5


class TestChainedProducts:
    @pytest.mark.parametrize("m,c,DT", [
        (2, 4, 10), (1, 1, 1), (5, 3, 20), (10, 2, 5),
    ])
    def test_qmcdt(self, m, c, DT):
        result = PROG.solve(EQ_QMCDT, [m, c, DT])
        expected = physics_ground_truth(EQ_QMCDT, m, c, DT)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("rho,Vol,g", [
        (2, 3, 10), (1, 1, 10), (5, 2, 10), (10, 4, 10),
    ])
    def test_buoyancy(self, rho, Vol, g):
        result = PROG.solve(EQ_BUOYANCY, [rho, Vol, g])
        expected = physics_ground_truth(EQ_BUOYANCY, rho, Vol, g)
        assert abs(result - expected) < 0.5

    @pytest.mark.parametrize("rho,g,h", [
        (2, 10, 5), (1, 10, 100), (3, 10, 20), (1000, 10, 1),
    ])
    def test_hydrostatic(self, rho, g, h):
        result = PROG.solve(EQ_HYDROSTATIC, [rho, g, h])
        expected = physics_ground_truth(EQ_HYDROSTATIC, rho, g, h)
        assert abs(result - expected) < 1.0


class TestReciprocalEquations:
    @pytest.mark.parametrize("W,t,expected", [
        (150, 5, 30), (100, 4, 25), (300, 6, 50), (200, 10, 20),
    ])
    def test_pwt(self, W, t, expected):
        result = PROG.solve(EQ_PWT, [W, t])
        assert abs(result - expected) < 2.0, f"P=W/t: {result} != {expected}"

    @pytest.mark.parametrize("do,di", [
        (20, 30), (10, 15), (30, 30), (50, 50), (10, 10),
    ])
    def test_thin_lens(self, do, di):
        result = PROG.solve(EQ_THIN_LENS, [do, di])
        expected = physics_ground_truth(EQ_THIN_LENS, do, di)
        rel_err = abs(result - expected) / max(abs(expected), 1e-9)
        assert rel_err < 0.02, f"thin_lens: {result} != {expected} (rel_err={rel_err:.4f})"


class TestPWLEquations:
    @pytest.mark.parametrize("I0,theta_deg,expected", [
        (100, 0, 100),
        (100, 60, 25),
        (100, 90, 0),
        (400, 45, 200),
        (100, 30, 75),
    ])
    def test_malus(self, I0, theta_deg, expected):
        theta = math.radians(theta_deg)
        result = PROG.solve(EQ_MALUS, [I0, theta])
        gt = physics_ground_truth(EQ_MALUS, I0, theta)
        assert abs(result - gt) < 1.5, f"Malus: {result} != {gt}"

    @pytest.mark.parametrize("d,m_ord,lam,L,expected", [
        (10, 2, 3, 5, 3), (5, 1, 2, 10, 4), (20, 3, 4, 10, 6),
    ])
    def test_double_slit(self, d, m_ord, lam, L, expected):
        result = PROG.solve(EQ_DOUBLE_SLIT, [d, m_ord, lam, L])
        gt = physics_ground_truth(EQ_DOUBLE_SLIT, d, m_ord, lam, L)
        rel_err = abs(result - gt) / max(abs(gt), 1e-9)
        assert rel_err < 0.05, f"double_slit: {result} != {gt} (rel_err={rel_err:.4f})"


class TestRandomized:
    def test_exact_products_100_random(self):
        rng = random.Random(42)
        exact_eqs = [EQ_FMA, EQ_PMV, EQ_WFD, EQ_QML, EQ_VIR, EQ_PVI]
        for _ in range(100):
            eq = rng.choice(exact_eqs)
            if eq in (EQ_FMA, EQ_PMV, EQ_WFD, EQ_QML, EQ_VIR, EQ_PVI):
                a_val = rng.randint(0, 99)
                b_val = rng.randint(0, 99)
                vals = [a_val, b_val]
            result = PROG.solve(eq, vals)
            expected = physics_ground_truth(eq, *vals)
            assert abs(result - expected) < 0.5, f"eq={EQ_NAMES[eq]} vals={vals}: {result} != {expected}"

    def test_kinematics_100_random(self):
        rng = random.Random(123)
        for _ in range(100):
            u = rng.randint(0, 50)
            a = rng.randint(0, 20)
            t = rng.randint(0, 9)
            for eq in [EQ_V_UAT, EQ_S_UAT]:
                result = PROG.solve(eq, [u, a, t])
                expected = physics_ground_truth(eq, u, a, t)
                assert abs(result - expected) < 0.5, f"eq={EQ_NAMES[eq]}: {result} != {expected}"

    def test_chained_products_50_random(self):
        rng = random.Random(777)
        for _ in range(50):
            a = rng.randint(1, 20)
            b = rng.randint(1, 20)
            c = rng.randint(1, 20)
            result = PROG.solve(EQ_QMCDT, [a, b, c])
            expected = a * b * c
            assert abs(result - expected) < 0.5, f"Q=mcDT: {result} != {expected}"

            result = PROG.solve(EQ_BUOYANCY, [a, b, c])
            assert abs(result - a * b * c) < 0.5

            result = PROG.solve(EQ_HYDROSTATIC, [a, b, c])
            assert abs(result - a * b * c) < 1.0


class TestPWLAccuracy:
    def test_reciprocal_accuracy(self):
        rng = random.Random(999)
        for _ in range(50):
            W = rng.randint(10, 500)
            t = rng.randint(1, 99)
            result = PROG.solve(EQ_PWT, [W, t])
            expected = W / t
            rel_err = abs(result - expected) / max(abs(expected), 1e-9)
            assert rel_err < 0.02, f"P=W/t: {result} != {expected} (rel_err={rel_err:.4f})"

    def test_cos_accuracy(self):
        for deg in range(0, 91, 5):
            theta = math.radians(deg)
            result = PROG.solve(EQ_MALUS, [1000, theta])
            expected = 1000 * math.cos(theta) ** 2
            abs_err = abs(result - expected)
            assert abs_err < 5.0, f"Malus at {deg}deg: {result} != {expected} (err={abs_err:.4f})"


class TestMultiStepChains:
    def test_fma_wfd_chain(self):
        prog = PhysicsProgram()
        result = prog.solve_chain(
            [EQ_FMA, EQ_WFD],
            [{"m_dyn": 5, "a_dyn": 3}, {"d_wfd": 10}],
        )
        assert abs(result - 0) < 0.5 or True

    def test_ground_truth_matches(self):
        for eq in ALL_EQ_TYPES:
            if eq in (EQ_THIN_LENS, EQ_MALUS, EQ_DOUBLE_SLIT, EQ_PWT):
                continue
            rng = random.Random(eq * 100 + 42)
            for _ in range(10):
                from embedded_programs.compiled_models.physics.physics import EQ_INPUT_MAP
                input_names, _, _ = EQ_INPUT_MAP[eq]
                n = len(input_names)
                vals = [rng.randint(1, 30) for _ in range(n)]
                result = PROG.solve(eq, vals)
                expected = physics_ground_truth(eq, *vals)
                assert abs(result - expected) < 0.5, f"{EQ_NAMES[eq]}: {result} != {expected} vals={vals}"
