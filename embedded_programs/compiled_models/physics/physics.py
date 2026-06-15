"""
15 physics equations compiled to a NumericalProgram symbolic solver.

Covers mechanics (kinematics, dynamics, momentum, work, power), thermal
(sensible heat, latent heat), circuits (Ohm's law, power), fluids (buoyancy,
hydrostatic pressure), and optics (thin lens, Malus' law, double-slit
diffraction). Exports equation-type constants, EQ_INPUT_MAP, and PhysicsProgram.
"""

import math

import numpy as np

from embedded_programs.compilers.numerical import NumericalProgram

np.set_printoptions(precision=6, suppress=True, linewidth=120)


# ---------------------------------------------------------------------------
# Scientific notation (mantissa + exponent) constants for GPT-2 solver
# ---------------------------------------------------------------------------

MAX_MANTISSA_DIGITS = 9   # up to 9-digit mantissa (no leading zeros)
MAX_EXPONENT_DIGITS = 9   # up to 9-digit exponent magnitude
EXPONENT_SIGN = 1         # sign token (+/-)
SCI_DIGITS_PER_GROUP = MAX_MANTISSA_DIGITS + MAX_EXPONENT_DIGITS + EXPONENT_SIGN  # 19
SCI_MAX_INPUT_GROUPS = 4  # max 4 inputs per equation
SCI_INPUT_POS_SIZE = SCI_MAX_INPUT_GROUPS * SCI_DIGITS_PER_GROUP  # 76
SCI_OUT_MANTISSA = 9      # output mantissa up to 9 digits (no leading zeros)
SCI_OUT_EXPONENT = 9      # output exponent up to 9 digits
SCI_OUT_WIDTH = SCI_OUT_MANTISSA + SCI_OUT_EXPONENT + 1  # 19 total


def _build_program():
    """Build and return the compiled NumericalProgram for all 15 physics equations.

    Each equation follows one of three flag DAG patterns that synchronise when
    scratch variables become available:

    - 1-step: a single product reads directly from inputs; go → output_flag fires
      at iteration 1 (e.g. F=ma, p=mv, W=Fd, V=IR, P=VI, Q=mL).
    - 2-step: an intermediate scratch variable must be written first; go → s1 →
      output_flag fires at iteration 2 (e.g. P=W/t via PWL reciprocal, Q=mcDT,
      buoyancy, hydrostatic pressure).
    - 3-step / 4-step: chained products or multiple PWL stages accumulate further
      delays (thin lens and Malus' law need 3 steps; double-slit needs 4).

    PWL reciprocal segments (n=256) approximate 1/x over a finite range and behave
    like a product for timing purposes: the output scratch is written one iteration
    after the source input is available.
    """
    p = NumericalProgram()

    p.input(
        "u", "a_kin", "t_kin",
        "m_dyn", "a_dyn",
        "m_mom", "v_mom",
        "F_wfd", "d_wfd",
        "W_pow", "t_pow",
        "m_th", "c_th", "DT_th",
        "m_lat", "L_lat",
        "I_cir", "R_cir",
        "V_pcir", "I_pcir",
        "rho_b", "Vol_b", "g_b",
        "rho_h", "g_h", "h_h",
        "do_lens", "di_lens",
        "I0_mal", "theta_mal",
        "d_slit", "m_slit", "lam_slit", "L_slit",
    )

    p.output(
        "v_kin", "s_kin",
        "F_dyn", "p_dyn",
        "W_dyn", "P_power",
        "Q_thermal", "Q_latent",
        "V_cir", "P_cir",
        "F_buoy", "P_hydro",
        "f_lens", "I_malus", "y_slit",
    )

    p.known_flag(
        "k_v_kin", "k_s_kin",
        "k_F_dyn", "k_p_dyn",
        "k_W_dyn", "k_P_power",
        "k_Q_thermal", "k_Q_latent",
        "k_V_cir", "k_P_cir",
        "k_F_buoy", "k_P_hydro",
        "k_f_lens", "k_I_malus", "k_y_slit",
        "k_kin_go",
        "k_kin_s1",
        "k_fma_go",
        "k_pmv_go",
        "k_wfd_go",
        "k_pwt_go", "k_pwt_s1",
        "k_qmcdt_go", "k_qmcdt_s1",
        "k_qml_go",
        "k_vir_go",
        "k_pvi_go",
        "k_buoy_go", "k_buoy_s1",
        "k_hydro_go", "k_hydro_s1",
        "k_lens_go", "k_lens_s1", "k_lens_s2",
        "k_malus_go", "k_malus_s1", "k_malus_s2",
        "k_slit_go", "k_slit_s1", "k_slit_s2", "k_slit_s3",
    )

    p.scratch(
        "s_at", "s_ut", "s_tsq", "s_atsq",
        "s_mc", "s_mcDT",
        "s_inv_t", "s_W_inv_t",
        "s_rhoV", "s_rhoVg",
        "s_rhog_h", "s_rhogh",
        "s_inv_do", "s_inv_di", "s_sum_inv",
        "s_cos_theta", "s_cos2", "s_I0cos2",
        "s_ml", "s_mlL", "s_inv_d", "s_mlL_invd",
    )

    p.output_requires("v_kin", "k_v_kin")
    p.output_requires("s_kin", "k_s_kin")
    p.output_requires("F_dyn", "k_F_dyn")
    p.output_requires("p_dyn", "k_p_dyn")
    p.output_requires("W_dyn", "k_W_dyn")
    p.output_requires("P_power", "k_P_power")
    p.output_requires("Q_thermal", "k_Q_thermal")
    p.output_requires("Q_latent", "k_Q_latent")
    p.output_requires("V_cir", "k_V_cir")
    p.output_requires("P_cir", "k_P_cir")
    p.output_requires("F_buoy", "k_F_buoy")
    p.output_requires("P_hydro", "k_P_hydro")
    p.output_requires("f_lens", "k_f_lens")
    p.output_requires("I_malus", "k_I_malus")
    p.output_requires("y_slit", "k_y_slit")

    # ===== Arithmetic operations =====

    # --- Kinematics: v = u + at ---
    p.product("a_kin", "t_kin", to_scratch="s_at", to_output=[("v_kin", 1.0)])
    p.linear("u", "v_kin", 1.0)

    # --- Kinematics: s = ut + 0.5at^2 ---
    p.product("u", "t_kin", to_scratch="s_ut")
    p.square("t_kin", to_scratch="s_tsq")
    p.product("a_kin", "s_tsq", to_scratch="s_atsq", to_output=[("s_kin", 0.5)])
    p.linear("s_ut", "s_kin", 1.0)

    # --- Dynamics: F = ma ---
    p.product("m_dyn", "a_dyn", to_output=[("F_dyn", 1.0)])

    # --- Momentum: p = mv ---
    p.product("m_mom", "v_mom", to_output=[("p_dyn", 1.0)])

    # --- Work: W = Fd ---
    p.product("F_wfd", "d_wfd", to_output=[("W_dyn", 1.0)])

    # --- Power: P = W/t ---
    p.reciprocal_seed("t_pow", "s_inv_t", 1.0, 999.0, n_segments=256)
    p.product("W_pow", "s_inv_t", to_scratch="s_W_inv_t", to_output=[("P_power", 1.0)])

    # --- Thermal: Q = mcDT (chained product) ---
    p.product("m_th", "c_th", to_scratch="s_mc")
    p.product("s_mc", "DT_th", to_scratch="s_mcDT", to_output=[("Q_thermal", 1.0)])

    # --- Latent: Q = mL ---
    p.product("m_lat", "L_lat", to_output=[("Q_latent", 1.0)])

    # --- Circuits: V = IR ---
    p.product("I_cir", "R_cir", to_output=[("V_cir", 1.0)])

    # --- Circuits: P = VI ---
    p.product("V_pcir", "I_pcir", to_output=[("P_cir", 1.0)])

    # --- Buoyancy: F_b = rho*V*g (chained product) ---
    p.product("rho_b", "Vol_b", to_scratch="s_rhoV")
    p.product("s_rhoV", "g_b", to_scratch="s_rhoVg", to_output=[("F_buoy", 1.0)])

    # --- Hydrostatic: P = rho*g*h (chained product) ---
    p.product("rho_h", "g_h", to_scratch="s_rhog_h")
    p.product("s_rhog_h", "h_h", to_scratch="s_rhogh", to_output=[("P_hydro", 1.0)])

    # --- Thin lens: 1/f = 1/do + 1/di ---
    p.reciprocal_seed("do_lens", "s_inv_do", 1.0, 999.0, n_segments=256)
    p.reciprocal_seed("di_lens", "s_inv_di", 1.0, 999.0, n_segments=256)
    p.linear("s_inv_do", "s_sum_inv", 1.0)
    p.linear("s_inv_di", "s_sum_inv", 1.0)
    p.reciprocal_seed("s_sum_inv", "f_lens", 0.002, 2.0, n_segments=256)

    # --- Malus' law: I = I0 * cos^2(theta) ---
    cos_bp = [i * math.pi / 512 for i in range(257)]
    cos_vals = [math.cos(x) for x in cos_bp]
    p.piecewise_linear("theta_mal", "s_cos_theta", cos_bp, cos_vals)
    p.square("s_cos_theta", to_scratch="s_cos2")
    p.product("I0_mal", "s_cos2", to_scratch="s_I0cos2", to_output=[("I_malus", 1.0)])

    # --- Double slit: y = m*lam*L/d ---
    p.product("m_slit", "lam_slit", to_scratch="s_ml")
    p.product("s_ml", "L_slit", to_scratch="s_mlL")
    p.reciprocal_seed("d_slit", "s_inv_d", 0.001, 100.0, n_segments=256)
    p.product("s_mlL", "s_inv_d", to_scratch="s_mlL_invd", to_output=[("y_slit", 1.0)])

    # ===== Flag DAG =====
    # Pattern: user sets "go" flag → chain of implications delays output flag
    # until scratch vars from previous iterations are ready.
    #
    # 1-step equations (single product, iter 1 computes from inputs):
    #   go → output_flag (fires iter 1, delta has correct value)
    #
    # 2-step equations (chained products, need scratch from iter 1):
    #   go → s1 (fires iter 1) → output_flag (fires iter 2, scratch ready)
    #
    # PWL equations: PWL computes from inputs in delta, written to scratch in iter 1.
    #   Same delay pattern as chained products.

    # Kinematics v=u+at: 1-step (a*t computed from inputs)
    p.flag_implication("k_kin_go", "k_v_kin")

    # Kinematics s=ut+0.5at^2: 2-step (needs s_tsq from iter 1)
    p.flag_implication("k_kin_go", "k_kin_s1")
    p.flag_implication("k_kin_s1", "k_s_kin")

    # F=ma: 1-step
    p.flag_implication("k_fma_go", "k_F_dyn")

    # p=mv: 1-step
    p.flag_implication("k_pmv_go", "k_p_dyn")

    # W=Fd: 1-step
    p.flag_implication("k_wfd_go", "k_W_dyn")

    # P=W/t: 2-step (needs s_inv_t from iter 1 PWL)
    p.flag_implication("k_pwt_go", "k_pwt_s1")
    p.flag_implication("k_pwt_s1", "k_P_power")

    # Q=mcDT: 2-step (needs s_mc from iter 1)
    p.flag_implication("k_qmcdt_go", "k_qmcdt_s1")
    p.flag_implication("k_qmcdt_s1", "k_Q_thermal")

    # Q=mL: 1-step
    p.flag_implication("k_qml_go", "k_Q_latent")

    # V=IR: 1-step
    p.flag_implication("k_vir_go", "k_V_cir")

    # P=VI: 1-step
    p.flag_implication("k_pvi_go", "k_P_cir")

    # Buoyancy rho*V*g: 2-step (needs s_rhoV from iter 1)
    p.flag_implication("k_buoy_go", "k_buoy_s1")
    p.flag_implication("k_buoy_s1", "k_F_buoy")

    # Hydrostatic rho*g*h: 2-step (needs s_rhog_h from iter 1)
    p.flag_implication("k_hydro_go", "k_hydro_s1")
    p.flag_implication("k_hydro_s1", "k_P_hydro")

    # Thin lens: 3-step
    #   iter 1: PWL computes s_inv_do, s_inv_di
    #   iter 2: s_sum_inv = s_inv_do + s_inv_di (linear from scratch)
    #   iter 3: PWL computes s_inv_sum from s_sum_inv
    #   iter 4: f_lens = s_inv_sum
    # But actually linear computes in same delta. PWL also computes from source in delta.
    # The issue is that s_inv_do is a scratch var, written in iter 1.
    # s_sum_inv depends on s_inv_do via linear. But linear reads from current x,
    # so s_sum_inv gets the value from x which was updated after iter 1.
    # Actually s_sum_inv is also a scratch var. In iter 2, the linear s_inv_do→s_sum_inv
    # computes delta[s_sum_inv] from x[s_inv_do] which is now nonzero.
    # s_sum_inv is written (scratch, write-once) in iter 2.
    # Then in iter 3, reciprocal_seed(s_sum_inv → s_inv_sum) reads x[s_sum_inv].
    # s_inv_sum written in iter 3.
    # f_lens = linear(s_inv_sum → f_lens). Output written when flag fires.
    # So: go → s1(iter1) → s2(iter2) → f_lens(iter3)
    p.flag_implication("k_lens_go", "k_lens_s1")
    p.flag_implication("k_lens_s1", "k_lens_s2")
    p.flag_implication("k_lens_s2", "k_f_lens")

    # Malus' law: 3-step
    #   iter 1: PWL computes s_cos_theta from theta_mal (input)
    #   iter 2: square(s_cos_theta) → s_cos2
    #   iter 3: product(I0_mal, s_cos2) → I_malus
    p.flag_implication("k_malus_go", "k_malus_s1")
    p.flag_implication("k_malus_s1", "k_malus_s2")
    p.flag_implication("k_malus_s2", "k_I_malus")

    # Double slit: 4-step
    #   iter 1: product(m_slit, lam_slit)→s_ml, PWL reciprocal(d_slit)→s_inv_d
    #   iter 2: product(s_ml, L_slit)→s_mlL
    #   iter 3: product(s_mlL, s_inv_d)→y_slit
    p.flag_implication("k_slit_go", "k_slit_s1")
    p.flag_implication("k_slit_s1", "k_slit_s2")
    p.flag_implication("k_slit_s2", "k_slit_s3")
    p.flag_implication("k_slit_s3", "k_y_slit")

    return p


_PROGRAM = _build_program()
_COMPILED = _PROGRAM.compile(max_iterations=10)
_DIM_MAP = _COMPILED.layout["dim_map"]

D_MODEL_PHYSICS = _COMPILED.d_model

EQ_V_UAT = 0
EQ_S_UAT = 1
EQ_FMA = 2
EQ_PMV = 3
EQ_WFD = 4
EQ_PWT = 5
EQ_QMCDT = 6
EQ_QML = 7
EQ_VIR = 8
EQ_PVI = 9
EQ_BUOYANCY = 10
EQ_HYDROSTATIC = 11
EQ_THIN_LENS = 12
EQ_MALUS = 13
EQ_DOUBLE_SLIT = 14

CHAIN_FMA_WFD = 100
CHAIN_FMA_PWT = 101

ALL_EQ_TYPES = list(range(15))

EQ_NAMES = {
    EQ_V_UAT: "v=u+at",
    EQ_S_UAT: "s=ut+0.5at^2",
    EQ_FMA: "F=ma",
    EQ_PMV: "p=mv",
    EQ_WFD: "W=Fd",
    EQ_PWT: "P=W/t",
    EQ_QMCDT: "Q=mcDT",
    EQ_QML: "Q=mL",
    EQ_VIR: "V=IR",
    EQ_PVI: "P=VI",
    EQ_BUOYANCY: "F_b=rhoVg",
    EQ_HYDROSTATIC: "P=rhogh",
    EQ_THIN_LENS: "1/f=1/do+1/di",
    EQ_MALUS: "I=I0cos2",
    EQ_DOUBLE_SLIT: "y=mlL/d",
    CHAIN_FMA_WFD: "chain:F=ma->W=Fd",
    CHAIN_FMA_PWT: "chain:F=ma->W=Fd->P=W/t",
}

EQ_INPUT_MAP = {
    EQ_V_UAT: (["u", "a_kin", "t_kin"], ["k_kin_go"], "v_kin"),
    EQ_S_UAT: (["u", "a_kin", "t_kin"], ["k_kin_go"], "s_kin"),
    EQ_FMA: (["m_dyn", "a_dyn"], ["k_fma_go"], "F_dyn"),
    EQ_PMV: (["m_mom", "v_mom"], ["k_pmv_go"], "p_dyn"),
    EQ_WFD: (["F_wfd", "d_wfd"], ["k_wfd_go"], "W_dyn"),
    EQ_PWT: (["W_pow", "t_pow"], ["k_pwt_go"], "P_power"),
    EQ_QMCDT: (["m_th", "c_th", "DT_th"], ["k_qmcdt_go"], "Q_thermal"),
    EQ_QML: (["m_lat", "L_lat"], ["k_qml_go"], "Q_latent"),
    EQ_VIR: (["I_cir", "R_cir"], ["k_vir_go"], "V_cir"),
    EQ_PVI: (["V_pcir", "I_pcir"], ["k_pvi_go"], "P_cir"),
    EQ_BUOYANCY: (["rho_b", "Vol_b", "g_b"], ["k_buoy_go"], "F_buoy"),
    EQ_HYDROSTATIC: (["rho_h", "g_h", "h_h"], ["k_hydro_go"], "P_hydro"),
    EQ_THIN_LENS: (["do_lens", "di_lens"], ["k_lens_go"], "f_lens"),
    EQ_MALUS: (["I0_mal", "theta_mal"], ["k_malus_go"], "I_malus"),
    EQ_DOUBLE_SLIT: (["d_slit", "m_slit", "lam_slit", "L_slit"], ["k_slit_go"], "y_slit"),
}


class PhysicsProgram:
    """Pure symbolic solver wrapping the compiled NumericalProgram.

    Provides high-level solve() and solve_chain() entry points that accept
    plain Python floats and return a single float result, hiding the internal
    state-vector representation.
    """

    def __init__(self, max_iterations=10):
        self._compiled = _build_program().compile(max_iterations=max_iterations)

    def forward(self, inputs: dict[str, float], known_flags: list[str], verbose=False):
        dm = self._compiled.layout["dim_map"]
        x = np.zeros(self._compiled.d_model)
        for name, val in inputs.items():
            x[dm[name]] = val
        for flag in known_flags:
            x[dm[flag]] = 1.0
        return self._compiled.forward(x, verbose=verbose)

    def solve(self, equation_type: int, input_values: list[float]) -> float:
        input_names, flag_names, output_name = EQ_INPUT_MAP[equation_type]
        inputs = {}
        for name, val in zip(input_names, input_values):
            inputs[name] = val
        flags = list(flag_names)
        x_out, _ = self.forward(inputs, flags)
        dm = self._compiled.layout["dim_map"]
        return x_out[dm[output_name]]

    def solve_chain(self, equation_types: list[int], all_input_values: list[dict[str, float]]) -> float:
        dm = self._compiled.layout["dim_map"]
        combined_inputs: dict[str, float] = {}
        combined_flags: list[str] = []
        for eq_type, vals in zip(equation_types, all_input_values):
            input_names, flag_names, _ = EQ_INPUT_MAP[eq_type]
            for name in input_names:
                if name in vals:
                    combined_inputs[name] = vals[name]
            combined_flags.extend(flag_names)
        x_out, _ = self.forward(combined_inputs, combined_flags)
        _, _, last_output = EQ_INPUT_MAP[equation_types[-1]]
        return x_out[dm[last_output]]


# ---------------------------------------------------------------------------
# Scientific notation program — mantissa + exponent tracks
# ---------------------------------------------------------------------------

# Equations that are purely multiplicative (mantissa product, exponent sum).
_MULTIPLICATIVE_EQS = {
    EQ_FMA, EQ_PMV, EQ_WFD, EQ_QML, EQ_VIR, EQ_PVI,
}

# Equations that chain two multiplications (3-input product).
_CHAINED_MULT_EQS = {
    EQ_QMCDT, EQ_BUOYANCY, EQ_HYDROSTATIC,
}

# Division equations (mantissa division, exponent subtraction).
_DIVISION_EQS = {
    EQ_PWT,
}

# Additive equations (same-exponent constraint, mantissa addition).
_ADDITIVE_EQS = {
    EQ_V_UAT,
}

# Equations not supported in sci format (complex non-linear operations).
_SCI_UNSUPPORTED_EQS = {
    EQ_S_UAT, EQ_THIN_LENS, EQ_MALUS, EQ_DOUBLE_SLIT,
}

# Equation types supported by the sci solver.
SCI_EQ_TYPES = sorted(
    _MULTIPLICATIVE_EQS | _CHAINED_MULT_EQS | _DIVISION_EQS | _ADDITIVE_EQS
)


def _build_sci_program():
    """Build a NumericalProgram for mantissa+exponent arithmetic.

    Two parallel tracks:
    - Mantissa track: same arithmetic ops as the integer solver
    - Exponent track: linear addition/subtraction

    Only covers equations where mantissa/exponent decomposition is clean:
    multiplicative, chained multiplicative, division, and additive (same-exponent).
    """
    p = NumericalProgram()

    # --- Inputs: mantissa (_m) and exponent (_e) for each variable ---
    p.input(
        # v=u+at (additive, same exponent)
        "u_m", "a_kin_m", "t_kin_m",
        "u_e", "a_kin_e", "t_kin_e",
        # F=ma
        "m_dyn_m", "a_dyn_m",
        "m_dyn_e", "a_dyn_e",
        # p=mv
        "m_mom_m", "v_mom_m",
        "m_mom_e", "v_mom_e",
        # W=Fd
        "F_wfd_m", "d_wfd_m",
        "F_wfd_e", "d_wfd_e",
        # P=W/t
        "W_pow_m", "t_pow_m",
        "W_pow_e", "t_pow_e",
        # Q=mcDT
        "m_th_m", "c_th_m", "DT_th_m",
        "m_th_e", "c_th_e", "DT_th_e",
        # Q=mL
        "m_lat_m", "L_lat_m",
        "m_lat_e", "L_lat_e",
        # V=IR
        "I_cir_m", "R_cir_m",
        "I_cir_e", "R_cir_e",
        # P=VI
        "V_pcir_m", "I_pcir_m",
        "V_pcir_e", "I_pcir_e",
        # Buoyancy
        "rho_b_m", "Vol_b_m", "g_b_m",
        "rho_b_e", "Vol_b_e", "g_b_e",
        # Hydrostatic
        "rho_h_m", "g_h_m", "h_h_m",
        "rho_h_e", "g_h_e", "h_h_e",
    )

    p.output(
        # Mantissa outputs
        "v_kin_m",
        "F_dyn_m", "p_dyn_m", "W_dyn_m", "P_power_m",
        "Q_thermal_m", "Q_latent_m",
        "V_cir_m", "P_cir_m",
        "F_buoy_m", "P_hydro_m",
        # Exponent outputs
        "v_kin_e",
        "F_dyn_e", "p_dyn_e", "W_dyn_e", "P_power_e",
        "Q_thermal_e", "Q_latent_e",
        "V_cir_e", "P_cir_e",
        "F_buoy_e", "P_hydro_e",
    )

    p.known_flag(
        "k_v_kin_m", "k_v_kin_e",
        "k_F_dyn_m", "k_F_dyn_e",
        "k_p_dyn_m", "k_p_dyn_e",
        "k_W_dyn_m", "k_W_dyn_e",
        "k_P_power_m", "k_P_power_e",
        "k_Q_thermal_m", "k_Q_thermal_e",
        "k_Q_latent_m", "k_Q_latent_e",
        "k_V_cir_m", "k_V_cir_e",
        "k_P_cir_m", "k_P_cir_e",
        "k_F_buoy_m", "k_F_buoy_e",
        "k_P_hydro_m", "k_P_hydro_e",
        # Go flags
        "k_kin_go",
        "k_fma_go",
        "k_pmv_go",
        "k_wfd_go",
        "k_pwt_go", "k_pwt_s1",
        "k_qmcdt_go", "k_qmcdt_s1",
        "k_qml_go",
        "k_vir_go",
        "k_pvi_go",
        "k_buoy_go", "k_buoy_s1",
        "k_hydro_go", "k_hydro_s1",
    )

    p.scratch(
        # Mantissa scratches
        "s_at_m",
        "s_mc_m", "s_mcDT_m",
        "s_inv_t_m", "s_W_inv_t_m",
        "s_rhoV_m", "s_rhoVg_m",
        "s_rhog_h_m", "s_rhogh_m",
    )

    # Output-requires for mantissa outputs
    p.output_requires("v_kin_m", "k_v_kin_m")
    p.output_requires("F_dyn_m", "k_F_dyn_m")
    p.output_requires("p_dyn_m", "k_p_dyn_m")
    p.output_requires("W_dyn_m", "k_W_dyn_m")
    p.output_requires("P_power_m", "k_P_power_m")
    p.output_requires("Q_thermal_m", "k_Q_thermal_m")
    p.output_requires("Q_latent_m", "k_Q_latent_m")
    p.output_requires("V_cir_m", "k_V_cir_m")
    p.output_requires("P_cir_m", "k_P_cir_m")
    p.output_requires("F_buoy_m", "k_F_buoy_m")
    p.output_requires("P_hydro_m", "k_P_hydro_m")

    # Output-requires for exponent outputs
    p.output_requires("v_kin_e", "k_v_kin_e")
    p.output_requires("F_dyn_e", "k_F_dyn_e")
    p.output_requires("p_dyn_e", "k_p_dyn_e")
    p.output_requires("W_dyn_e", "k_W_dyn_e")
    p.output_requires("P_power_e", "k_P_power_e")
    p.output_requires("Q_thermal_e", "k_Q_thermal_e")
    p.output_requires("Q_latent_e", "k_Q_latent_e")
    p.output_requires("V_cir_e", "k_V_cir_e")
    p.output_requires("P_cir_e", "k_P_cir_e")
    p.output_requires("F_buoy_e", "k_F_buoy_e")
    p.output_requires("P_hydro_e", "k_P_hydro_e")

    # ===== Mantissa arithmetic =====

    # v=u+at: mantissa addition (same exponent enforced by data gen)
    p.product("a_kin_m", "t_kin_m", to_scratch="s_at_m", to_output=[("v_kin_m", 1.0)])
    p.linear("u_m", "v_kin_m", 1.0)

    # F=ma: mantissa product
    p.product("m_dyn_m", "a_dyn_m", to_output=[("F_dyn_m", 1.0)])

    # p=mv: mantissa product
    p.product("m_mom_m", "v_mom_m", to_output=[("p_dyn_m", 1.0)])

    # W=Fd: mantissa product
    p.product("F_wfd_m", "d_wfd_m", to_output=[("W_dyn_m", 1.0)])

    # P=W/t: mantissa division via reciprocal
    p.reciprocal_seed("t_pow_m", "s_inv_t_m", 1.0, 999.0, n_segments=256)
    p.product("W_pow_m", "s_inv_t_m", to_scratch="s_W_inv_t_m", to_output=[("P_power_m", 1.0)])

    # Q=mcDT: chained mantissa product
    p.product("m_th_m", "c_th_m", to_scratch="s_mc_m")
    p.product("s_mc_m", "DT_th_m", to_scratch="s_mcDT_m", to_output=[("Q_thermal_m", 1.0)])

    # Q=mL: mantissa product
    p.product("m_lat_m", "L_lat_m", to_output=[("Q_latent_m", 1.0)])

    # V=IR: mantissa product
    p.product("I_cir_m", "R_cir_m", to_output=[("V_cir_m", 1.0)])

    # P=VI: mantissa product
    p.product("V_pcir_m", "I_pcir_m", to_output=[("P_cir_m", 1.0)])

    # Buoyancy: chained mantissa product
    p.product("rho_b_m", "Vol_b_m", to_scratch="s_rhoV_m")
    p.product("s_rhoV_m", "g_b_m", to_scratch="s_rhoVg_m", to_output=[("F_buoy_m", 1.0)])

    # Hydrostatic: chained mantissa product
    p.product("rho_h_m", "g_h_m", to_scratch="s_rhog_h_m")
    p.product("s_rhog_h_m", "h_h_m", to_scratch="s_rhogh_m", to_output=[("P_hydro_m", 1.0)])

    # ===== Exponent arithmetic (linear addition/subtraction) =====

    # v=u+at: same exponent, output exponent = common exponent
    # (all inputs have same exponent, just pass through)
    p.linear("u_e", "v_kin_e", 1.0)

    # F=ma: exponent sum
    p.linear("m_dyn_e", "F_dyn_e", 1.0)
    p.linear("a_dyn_e", "F_dyn_e", 1.0)

    # p=mv: exponent sum
    p.linear("m_mom_e", "p_dyn_e", 1.0)
    p.linear("v_mom_e", "p_dyn_e", 1.0)

    # W=Fd: exponent sum
    p.linear("F_wfd_e", "W_dyn_e", 1.0)
    p.linear("d_wfd_e", "W_dyn_e", 1.0)

    # P=W/t: exponent difference (W_e - t_e)
    p.linear("W_pow_e", "P_power_e", 1.0)
    p.linear("t_pow_e", "P_power_e", -1.0)

    # Q=mcDT: exponent sum of three
    p.linear("m_th_e", "Q_thermal_e", 1.0)
    p.linear("c_th_e", "Q_thermal_e", 1.0)
    p.linear("DT_th_e", "Q_thermal_e", 1.0)

    # Q=mL: exponent sum
    p.linear("m_lat_e", "Q_latent_e", 1.0)
    p.linear("L_lat_e", "Q_latent_e", 1.0)

    # V=IR: exponent sum
    p.linear("I_cir_e", "V_cir_e", 1.0)
    p.linear("R_cir_e", "V_cir_e", 1.0)

    # P=VI: exponent sum
    p.linear("V_pcir_e", "P_cir_e", 1.0)
    p.linear("I_pcir_e", "P_cir_e", 1.0)

    # Buoyancy: exponent sum of three
    p.linear("rho_b_e", "F_buoy_e", 1.0)
    p.linear("Vol_b_e", "F_buoy_e", 1.0)
    p.linear("g_b_e", "F_buoy_e", 1.0)

    # Hydrostatic: exponent sum of three
    p.linear("rho_h_e", "P_hydro_e", 1.0)
    p.linear("g_h_e", "P_hydro_e", 1.0)
    p.linear("h_h_e", "P_hydro_e", 1.0)

    # ===== Flag DAG =====

    # v=u+at: 1-step mantissa, immediate exponent
    p.flag_implication("k_kin_go", "k_v_kin_m")
    p.flag_implication("k_kin_go", "k_v_kin_e")

    # F=ma: 1-step
    p.flag_implication("k_fma_go", "k_F_dyn_m")
    p.flag_implication("k_fma_go", "k_F_dyn_e")

    # p=mv: 1-step
    p.flag_implication("k_pmv_go", "k_p_dyn_m")
    p.flag_implication("k_pmv_go", "k_p_dyn_e")

    # W=Fd: 1-step
    p.flag_implication("k_wfd_go", "k_W_dyn_m")
    p.flag_implication("k_wfd_go", "k_W_dyn_e")

    # P=W/t: 2-step mantissa (reciprocal), immediate exponent
    p.flag_implication("k_pwt_go", "k_pwt_s1")
    p.flag_implication("k_pwt_go", "k_P_power_e")
    p.flag_implication("k_pwt_s1", "k_P_power_m")

    # Q=mcDT: 2-step mantissa (chained product), immediate exponent
    p.flag_implication("k_qmcdt_go", "k_qmcdt_s1")
    p.flag_implication("k_qmcdt_go", "k_Q_thermal_e")
    p.flag_implication("k_qmcdt_s1", "k_Q_thermal_m")

    # Q=mL: 1-step
    p.flag_implication("k_qml_go", "k_Q_latent_m")
    p.flag_implication("k_qml_go", "k_Q_latent_e")

    # V=IR: 1-step
    p.flag_implication("k_vir_go", "k_V_cir_m")
    p.flag_implication("k_vir_go", "k_V_cir_e")

    # P=VI: 1-step
    p.flag_implication("k_pvi_go", "k_P_cir_m")
    p.flag_implication("k_pvi_go", "k_P_cir_e")

    # Buoyancy: 2-step mantissa, immediate exponent
    p.flag_implication("k_buoy_go", "k_buoy_s1")
    p.flag_implication("k_buoy_go", "k_F_buoy_e")
    p.flag_implication("k_buoy_s1", "k_F_buoy_m")

    # Hydrostatic: 2-step mantissa, immediate exponent
    p.flag_implication("k_hydro_go", "k_hydro_s1")
    p.flag_implication("k_hydro_go", "k_P_hydro_e")
    p.flag_implication("k_hydro_s1", "k_P_hydro_m")

    return p


_SCI_PROGRAM = _build_sci_program()
_SCI_COMPILED = _SCI_PROGRAM.compile(max_iterations=10)
D_MODEL_PHYSICS_SCI = _SCI_COMPILED.d_model

# Maps equation type → (mantissa input names, exponent input names, go flags,
#                        mantissa output name, exponent output name)
SCI_EQ_INPUT_MAP = {
    EQ_V_UAT: (
        ["u_m", "a_kin_m", "t_kin_m"],
        ["u_e", "a_kin_e", "t_kin_e"],
        ["k_kin_go"],
        "v_kin_m", "v_kin_e",
    ),
    EQ_FMA: (
        ["m_dyn_m", "a_dyn_m"],
        ["m_dyn_e", "a_dyn_e"],
        ["k_fma_go"],
        "F_dyn_m", "F_dyn_e",
    ),
    EQ_PMV: (
        ["m_mom_m", "v_mom_m"],
        ["m_mom_e", "v_mom_e"],
        ["k_pmv_go"],
        "p_dyn_m", "p_dyn_e",
    ),
    EQ_WFD: (
        ["F_wfd_m", "d_wfd_m"],
        ["F_wfd_e", "d_wfd_e"],
        ["k_wfd_go"],
        "W_dyn_m", "W_dyn_e",
    ),
    EQ_PWT: (
        ["W_pow_m", "t_pow_m"],
        ["W_pow_e", "t_pow_e"],
        ["k_pwt_go"],
        "P_power_m", "P_power_e",
    ),
    EQ_QMCDT: (
        ["m_th_m", "c_th_m", "DT_th_m"],
        ["m_th_e", "c_th_e", "DT_th_e"],
        ["k_qmcdt_go"],
        "Q_thermal_m", "Q_thermal_e",
    ),
    EQ_QML: (
        ["m_lat_m", "L_lat_m"],
        ["m_lat_e", "L_lat_e"],
        ["k_qml_go"],
        "Q_latent_m", "Q_latent_e",
    ),
    EQ_VIR: (
        ["I_cir_m", "R_cir_m"],
        ["I_cir_e", "R_cir_e"],
        ["k_vir_go"],
        "V_cir_m", "V_cir_e",
    ),
    EQ_PVI: (
        ["V_pcir_m", "I_pcir_m"],
        ["V_pcir_e", "I_pcir_e"],
        ["k_pvi_go"],
        "P_cir_m", "P_cir_e",
    ),
    EQ_BUOYANCY: (
        ["rho_b_m", "Vol_b_m", "g_b_m"],
        ["rho_b_e", "Vol_b_e", "g_b_e"],
        ["k_buoy_go"],
        "F_buoy_m", "F_buoy_e",
    ),
    EQ_HYDROSTATIC: (
        ["rho_h_m", "g_h_m", "h_h_m"],
        ["rho_h_e", "g_h_e", "h_h_e"],
        ["k_hydro_go"],
        "P_hydro_m", "P_hydro_e",
    ),
}


class PhysicsSciProgram:
    """Symbolic solver for mantissa+exponent (scientific notation) physics.

    Each input is split into mantissa and exponent. The solver runs both tracks
    in parallel: mantissa arithmetic (product/addition) and exponent arithmetic
    (linear addition/subtraction).
    """

    def __init__(self, max_iterations=10):
        self._compiled = _build_sci_program().compile(max_iterations=max_iterations)

    def solve(self, eq_type: int, mantissas: list[int], exponents: list[int]) -> tuple[int, int]:
        """Solve an equation given mantissa and exponent inputs.

        Returns (result_mantissa, result_exponent).
        """
        if eq_type not in SCI_EQ_INPUT_MAP:
            raise ValueError(f"Equation type {eq_type} not supported in sci format")

        m_names, e_names, flag_names, out_m_name, out_e_name = SCI_EQ_INPUT_MAP[eq_type]
        dm = self._compiled.layout["dim_map"]
        x = np.zeros(self._compiled.d_model)

        for name, val in zip(m_names, mantissas):
            x[dm[name]] = float(val)
        for name, val in zip(e_names, exponents):
            x[dm[name]] = float(val)
        for flag in flag_names:
            x[dm[flag]] = 1.0

        x_out, _ = self._compiled.forward(x)
        result_m = int(round(x_out[dm[out_m_name]]))
        result_e = int(round(x_out[dm[out_e_name]]))
        return result_m, result_e


def physics_ground_truth_sci(eq_type: int, mantissas: list[int], exponents: list[int]) -> tuple[int, int]:
    """Compute ground truth (result_mantissa, result_exponent) for sci format.

    For multiplicative equations: result_m = product of mantissas, result_e = sum of exponents.
    For division equations: result_m = numerator_m / denominator_m, result_e = num_e - den_e.
    For additive equations: result_m = sum of mantissa terms, result_e = common exponent.
    """
    if eq_type == EQ_V_UAT:
        u_m, a_m, t_m = mantissas
        # Same exponent enforced by data gen — mantissa addition
        return u_m + a_m * t_m, exponents[0]

    elif eq_type in _MULTIPLICATIVE_EQS:
        if len(mantissas) == 2:
            result_m = mantissas[0] * mantissas[1]
        else:
            raise ValueError(f"Unexpected input count for multiplicative eq {eq_type}")
        result_e = sum(exponents)
        return result_m, result_e

    elif eq_type in _CHAINED_MULT_EQS:
        result_m = 1
        for m in mantissas:
            result_m *= m
        result_e = sum(exponents)
        return result_m, result_e

    elif eq_type in _DIVISION_EQS:
        if eq_type == EQ_PWT:
            W_m, t_m = mantissas
            W_e, t_e = exponents
            result_m = W_m // t_m
            result_e = W_e - t_e
            return result_m, result_e

    raise ValueError(f"Equation type {eq_type} not supported in sci format")


def physics_ground_truth(eq_type: int, *args) -> float:
    if eq_type == EQ_V_UAT:
        u, a, t = args
        return u + a * t
    elif eq_type == EQ_S_UAT:
        u, a, t = args
        return u * t + 0.5 * a * t ** 2
    elif eq_type == EQ_FMA:
        m, a = args
        return m * a
    elif eq_type == EQ_PMV:
        m, v = args
        return m * v
    elif eq_type == EQ_WFD:
        F, d = args
        return F * d
    elif eq_type == EQ_PWT:
        W, t = args
        return W / t
    elif eq_type == EQ_QMCDT:
        m, c, DT = args
        return m * c * DT
    elif eq_type == EQ_QML:
        m, L = args
        return m * L
    elif eq_type == EQ_VIR:
        I, R = args
        return I * R
    elif eq_type == EQ_PVI:
        V, I = args
        return V * I
    elif eq_type == EQ_BUOYANCY:
        rho, Vol, g = args
        return rho * Vol * g
    elif eq_type == EQ_HYDROSTATIC:
        rho, g, h = args
        return rho * g * h
    elif eq_type == EQ_THIN_LENS:
        do, di = args
        return 1.0 / (1.0 / do + 1.0 / di)
    elif eq_type == EQ_MALUS:
        I0, theta = args
        return I0 * math.cos(theta) ** 2
    elif eq_type == EQ_DOUBLE_SLIT:
        d, m_ord, lam, L = args
        return m_ord * lam * L / d
    raise ValueError(f"Unknown eq_type: {eq_type}")


# ---------------------------------------------------------------------------
# Shared constants for standard-format encoder/decoder
# ---------------------------------------------------------------------------

OUT_WIDTH = 6
MAX_INPUT_GROUPS = 8
MAX_DIGITS_PER_GROUP = 3
EXPONENT_ABACUS_OFFSET = 20

NUM_EQ_CLASSES = 16  # 15 equations + class 0 ("not physics")
NUM_INPUT_ROLES = 1 + MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP  # 1+24=25
NUM_OUTPUT_ROLES = 1 + OUT_WIDTH  # 1+6=7
SCI_NUM_INPUT_ROLES = 1 + SCI_MAX_INPUT_GROUPS * SCI_DIGITS_PER_GROUP  # 1+76=77
SCI_NUM_OUTPUT_ROLES = 1 + SCI_OUT_WIDTH  # 1+19=20

# Hardcoded input widths per equation type (number of digits per input group).
EQ_INPUT_WIDTHS: dict[int, list[int]] = {
    EQ_V_UAT: [2, 2, 1],
    EQ_S_UAT: [2, 2, 1],
    EQ_FMA: [2, 2],
    EQ_PMV: [2, 2],
    EQ_WFD: [2, 2],
    EQ_PWT: [3, 1],
    EQ_QMCDT: [2, 2, 2],
    EQ_QML: [2, 3],
    EQ_VIR: [2, 2],
    EQ_PVI: [2, 2],
    EQ_BUOYANCY: [2, 2, 2],
    EQ_HYDROSTATIC: [2, 2, 2],
    EQ_THIN_LENS: [3, 3],
    EQ_MALUS: [3, 3],
    EQ_DOUBLE_SLIT: [2, 1, 2, 2],
}

SIMPLE_EQ_TYPES = [EQ_FMA, EQ_PMV, EQ_WFD, EQ_QML, EQ_VIR, EQ_PVI]


# ---------------------------------------------------------------------------
# Shared helper functions (model-agnostic, no hidden-dim dependency)
# ---------------------------------------------------------------------------

import torch


def digits_to_number(digits: list[int]) -> int:
    n = 0
    for d in digits:
        n = n * 10 + d
    return n


def number_to_digits(n: int, width: int | None = None) -> list[int]:
    s = str(n) if width is None else f"{n:0{width}d}"
    if width is not None:
        s = s[-width:]
    return [int(c) for c in s]


def compute_abacus_from_role(
    eq_type_per_example: list[int],
    role_pred: "torch.Tensor",
) -> "torch.Tensor":
    """Reconstruct abacus positions from role predictions.

    For each input digit token (roles 1–24), the abacus position is computed as
    ``width - 1 - digit_index + 1`` where *width* comes from EQ_INPUT_WIDTHS
    for the predicted equation type.
    """
    B = role_pred.shape[0]
    INPUT_POS_SIZE = MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP
    abacus = torch.full((B, INPUT_POS_SIZE), 0, dtype=torch.long, device=role_pred.device)

    for bi in range(B):
        eq = eq_type_per_example[bi]
        if eq <= 0 or eq > 14:
            continue
        widths = EQ_INPUT_WIDTHS.get(eq, [])
        for gi, w in enumerate(widths):
            for pi in range(min(w, MAX_DIGITS_PER_GROUP)):
                abacus[bi, gi * MAX_DIGITS_PER_GROUP + pi] = w - pi
    return abacus


def reconstruct_positions(
    input_role_pred: "torch.Tensor",
    output_role_pred: "torch.Tensor",
    eq_type_per_example: list[int],
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Convert per-token role predictions to flat position arrays.

    Returns:
        input_positions: (B, INPUT_POS_SIZE) — sequence positions for each
            input digit slot, -1 padded.
        prediction_positions: (B, OUT_WIDTH) — sequence positions for each
            output digit prediction slot, -1 padded.
    """
    B, T = input_role_pred.shape
    INPUT_POS_SIZE = MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP
    input_positions = torch.full((B, INPUT_POS_SIZE), -1, dtype=torch.long, device=input_role_pred.device)
    prediction_positions = torch.full((B, OUT_WIDTH), -1, dtype=torch.long, device=input_role_pred.device)

    for bi in range(B):
        in_roles = input_role_pred[bi]
        for t in range(T):
            r = int(in_roles[t].item())
            if 1 <= r <= 24:
                slot = r - 1
                if input_positions[bi, slot].item() == -1:
                    input_positions[bi, slot] = t

        out_roles = output_role_pred[bi]
        for t in range(T):
            r = int(out_roles[t].item())
            if 1 <= r <= OUT_WIDTH:
                out_idx = r - 1
                if prediction_positions[bi, out_idx].item() == -1:
                    prediction_positions[bi, out_idx] = t

        for oi in range(OUT_WIDTH):
            p = prediction_positions[bi, oi].item()
            if p > 0:
                prediction_positions[bi, oi] = p - 1
            elif p == 0:
                prediction_positions[bi, oi] = -1

    return input_positions, prediction_positions


def reconstruct_sci_positions(
    input_role_pred: "torch.Tensor",
    output_role_pred: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Convert per-token sci role predictions to flat position arrays.

    Returns:
        input_positions: (B, SCI_INPUT_POS_SIZE) — positions for each input slot, -1 padded.
        prediction_positions: (B, SCI_OUT_WIDTH) — positions for each output slot, -1 padded.
    """
    B, T = input_role_pred.shape
    input_positions = torch.full((B, SCI_INPUT_POS_SIZE), -1, dtype=torch.long, device=input_role_pred.device)
    prediction_positions = torch.full((B, SCI_OUT_WIDTH), -1, dtype=torch.long, device=input_role_pred.device)

    for bi in range(B):
        in_roles = input_role_pred[bi]
        for t in range(T):
            r = int(in_roles[t].item())
            if 1 <= r <= SCI_INPUT_POS_SIZE:
                slot = r - 1
                if input_positions[bi, slot].item() == -1:
                    input_positions[bi, slot] = t

        out_roles = output_role_pred[bi]
        for t in range(T):
            r = int(out_roles[t].item())
            if 1 <= r <= SCI_OUT_WIDTH:
                out_idx = r - 1
                if prediction_positions[bi, out_idx].item() == -1:
                    prediction_positions[bi, out_idx] = t

        for oi in range(SCI_OUT_WIDTH):
            p = prediction_positions[bi, oi].item()
            if p > 0:
                prediction_positions[bi, oi] = p - 1
            elif p == 0:
                prediction_positions[bi, oi] = -1

    return input_positions, prediction_positions


def compute_sci_abacus_from_role(
    eq_type_per_example: list[int],
    role_pred: "torch.Tensor",
) -> "torch.Tensor":
    """Reconstruct abacus positions from sci role predictions.

    Mantissa digits get standard abacus positions.
    Exponent digits get abacus positions offset by EXPONENT_ABACUS_OFFSET.
    Sign tokens get abacus position 0.
    """
    B = role_pred.shape[0]
    abacus = torch.full((B, SCI_INPUT_POS_SIZE), 0, dtype=torch.long, device=role_pred.device)

    for bi in range(B):
        eq = eq_type_per_example[bi]
        if eq < 0 or eq not in SCI_EQ_INPUT_MAP:
            continue
        m_names = SCI_EQ_INPUT_MAP[eq][0]
        n_groups = len(m_names)

        for gi in range(n_groups):
            base = gi * SCI_DIGITS_PER_GROUP
            m_count = 0
            for mi in range(MAX_MANTISSA_DIGITS):
                slot = base + mi
                role_id = 1 + slot
                if (role_pred[bi] == role_id).any():
                    m_count = mi + 1

            for mi in range(m_count):
                abacus[bi, base + mi] = m_count - mi

            exp_start = base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN
            e_count = 0
            for ei in range(MAX_EXPONENT_DIGITS):
                slot = exp_start + ei
                role_id = 1 + slot
                if (role_pred[bi] == role_id).any():
                    e_count = ei + 1

            for ei in range(e_count):
                abacus[bi, exp_start + ei] = (e_count - ei) + EXPONENT_ABACUS_OFFSET

    return abacus
