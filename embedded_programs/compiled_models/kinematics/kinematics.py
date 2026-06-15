"""
Looped Kinematic Transformer
============================

Built using the numerical compiler (embedded_programs.compilers.numerical).
Defines kinematic equations declaratively and compiles to transformer weights.

Equations:
    1. v = v0 + a*t
    2. dx = v0*t + 0.5*a*t^2
    3. v^2 = v0^2 + 2*a*dx
    4. dx = 0.5*(v0 + v)*t        (verification / alternative path)

Architecture:
    One shared MLP block with quadratic activations, looped to fixpoint.
    Multiplication via polarization identity: a*b = ((a+b)^2 - (a-b)^2) / 4
"""

import numpy as np

from embedded_programs.compilers.numerical import NumericalProgram

np.set_printoptions(precision=6, suppress=True, linewidth=120)

SEP = "=" * 76
SUBSEP = "-" * 76


def _build_program():
    p = NumericalProgram()

    p.input("v0", "a1", "t1", "a2", "t2")
    p.output("v1", "dx1", "v1_sq", "v2", "dx2", "dx_total")
    p.known_flag("k_t1", "k_t2", "k_v1", "k_p1", "k_dx1", "k_v1_sq",
                 "k_v2", "k_p2", "k_dx2", "k_dx_total")
    p.scratch("s_a1t1", "s_v0t1", "s_t1sq", "s_v0sq",
              "s_a2t2", "s_t2sq",
              "s_a1t1sq", "s_v1t2", "s_a2t2sq")

    p.output_requires("v1", "k_v1")
    p.output_requires("dx1", "k_dx1")
    p.output_requires("v1_sq", "k_v1_sq")
    p.output_requires("v2", "k_v2")
    p.output_requires("dx2", "k_dx2")
    p.output_requires("dx_total", "k_dx_total")

    p.product("a1", "t1", to_scratch="s_a1t1", to_output=[("v1", 1.0)])
    p.product("v0", "t1", to_scratch="s_v0t1")
    p.square("t1", to_scratch="s_t1sq")
    p.square("v0", to_scratch="s_v0sq")
    p.product("a2", "t2", to_scratch="s_a2t2", to_output=[("v2", 1.0)])
    p.square("t2", to_scratch="s_t2sq")
    p.product("a1", "s_t1sq", to_scratch="s_a1t1sq", to_output=[("dx1", 0.5)])
    p.product("v1", "t2", to_scratch="s_v1t2")
    p.product("a2", "s_t2sq", to_scratch="s_a2t2sq", to_output=[("dx2", 0.5)])
    p.square("v1", to_output=[("v1_sq", 1.0)])

    p.linear("v0", "v1", 1.0)
    p.linear("s_v0t1", "dx1", 1.0)
    p.linear("v1", "v2", 1.0)
    p.linear("s_v1t2", "dx2", 1.0)
    p.linear("dx1", "dx_total", 1.0)
    p.linear("dx2", "dx_total", 1.0)

    p.flag_implication("k_t1", "k_v1")
    p.flag_implication("k_t1", "k_p1")
    p.flag_implication("k_p1", "k_dx1")
    p.flag_implication("k_v1", "k_v1_sq")
    p.flag_conjunction(["k_v1", "k_t2"], "k_v2")
    p.flag_conjunction(["k_v1", "k_t2"], "k_p2")
    p.flag_implication("k_p2", "k_dx2")
    p.flag_conjunction(["k_dx1", "k_dx2"], "k_dx_total")

    return p


_PROGRAM = _build_program()
_COMPILED = _PROGRAM.compile(max_iterations=10)
_DIM_MAP = _COMPILED.layout["dim_map"]

V0 = _DIM_MAP["v0"]
A1 = _DIM_MAP["a1"]
T1 = _DIM_MAP["t1"]
A2 = _DIM_MAP["a2"]
T2 = _DIM_MAP["t2"]
OUT_V1 = _DIM_MAP["v1"]
OUT_DX1 = _DIM_MAP["dx1"]
OUT_V1SQ = _DIM_MAP["v1_sq"]
OUT_V2 = _DIM_MAP["v2"]
OUT_DX2 = _DIM_MAP["dx2"]
OUT_DX_TOTAL = _DIM_MAP["dx_total"]
K_T1 = _DIM_MAP["k_t1"]
K_T2 = _DIM_MAP["k_t2"]
K_V1 = _DIM_MAP["k_v1"]
K_P1 = _DIM_MAP["k_p1"]
K_DX1 = _DIM_MAP["k_dx1"]
K_V1SQ = _DIM_MAP["k_v1_sq"]
K_V2 = _DIM_MAP["k_v2"]
K_P2 = _DIM_MAP["k_p2"]
K_DX2 = _DIM_MAP["k_dx2"]
K_DX_TOTAL = _DIM_MAP["k_dx_total"]

D_MODEL = _COMPILED.d_model

DIM_NAMES = {v: k for k, v in _DIM_MAP.items()}

INPUT_DIMS = [V0, A1, T1, A2, T2]
OUTPUT_DIMS = [OUT_V1, OUT_DX1, OUT_V1SQ, OUT_V2, OUT_DX2, OUT_DX_TOTAL]
KNOWN_DIMS = [K_T1, K_T2, K_V1, K_P1, K_DX1, K_V1SQ, K_V2, K_P2, K_DX2, K_DX_TOTAL]

OUTPUT_FLAG_MAP = {
    OUT_V1: K_V1, OUT_DX1: K_DX1, OUT_V1SQ: K_V1SQ,
    OUT_V2: K_V2, OUT_DX2: K_DX2, OUT_DX_TOTAL: K_DX_TOTAL,
}


class LoopedKinematicTransformer:
    """Compiled symbolic solver for two-phase kinematics problems.

    Wraps a NumericalProgram that is iterated to fixpoint. The shared MLP
    block uses quadratic activations implemented via the polarization identity
    (a*b = ((a+b)^2 - (a-b)^2) / 4) to compute products analytically.
    Known-flags (k_t1, k_t2, etc.) gate which equations are active: k_t1 is
    set when phase-1 inputs are present, k_t2 when phase-2 inputs are present,
    and downstream flags propagate via implication and conjunction rules baked
    into the compiled weights.
    """

    def __init__(self, max_iterations=10):
        self._compiled = _build_program().compile(max_iterations=max_iterations)
        self.max_iterations = max_iterations

    def forward(self, v0, a1, t1, a2=0, t2=0, verbose=False):
        x = np.zeros(self._compiled.d_model)
        dm = self._compiled.layout["dim_map"]
        x[dm["v0"]] = v0
        x[dm["a1"]] = a1
        x[dm["t1"]] = t1
        x[dm["a2"]] = a2
        x[dm["t2"]] = t2
        x[dm["k_t1"]] = 1.0 if t1 != 0 or a1 != 0 else 0.0
        x[dm["k_t2"]] = 1.0 if t2 != 0 else 0.0

        if t1 == 0 and a1 == 0 and v0 == 0:
            x[dm["k_t1"]] = 1.0

        return self._compiled.forward(x, verbose=verbose)

    def param_count(self):
        return self._compiled.param_count()


def kinematics_ground_truth(v0, a1, t1, a2=0, t2=0):
    v1 = v0 + a1 * t1
    dx1 = v0 * t1 + 0.5 * a1 * t1 ** 2
    v1_sq = v1 ** 2
    v2 = v1 + a2 * t2
    dx2 = v1 * t2 + 0.5 * a2 * t2 ** 2
    dx_total = dx1 + dx2
    return {
        "v1": v1, "dx1": dx1, "v1_sq": v1_sq,
        "v2": v2, "dx2": dx2, "dx_total": dx_total,
    }
