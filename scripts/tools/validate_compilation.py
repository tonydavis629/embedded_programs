"""
Validate all three compilation pipelines end-to-end.

For each pipeline:
    1. Define the symbolic program
    2. Compile it into transformer weights
    3. Run both symbolic and compiled versions on identical inputs
    4. Verify exact equivalence

Pipelines validated:
    1. RASP compiler     -- fixed-depth transformer (sequence permutations)
    2. FOL engine        -- universal looped transformer (first-order logic)
    3. Kinematics engine -- universal looped transformer (physics equations)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

SEP = "=" * 76
SUBSEP = "-" * 76

passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"    PASS  {name}")
    else:
        failed += 1
        print(f"    FAIL  {name}")


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE 1: RASP -> FIXED-DEPTH TRANSFORMER
# ════════════════════════════════════════════════════════════════════════════

def validate_rasp():
    print(f"\n{SEP}")
    print("  PIPELINE 1: RASP -> Fixed-Depth Transformer Weights")
    print(f"{SEP}")

    from embedded_programs.compilers.rasp import RASPCompiler

    SEQ_LEN = 6
    VOCAB = 10

    print("\n  Program: REVERSE")
    print("    RASP: sel = select(indices, n-1-indices, ==)")
    print("          reverse = aggregate(sel, tokens)")
    print("    Compiled: W_Q[pos_i] = one_hot(N-1-i), W_K[pos_i] = one_hot(i)")
    print()

    c = RASPCompiler(seq_len=SEQ_LEN, vocab_size=VOCAB)
    idx = c.indices(); tok = c.tokens()
    rev = c.map(idx, lambda i, n: n - 1 - i)
    sel = c.select(keys=idx, queries=rev)
    c.aggregate(sel, tok)
    model = c.compile()

    total, nonzero = model.param_summary()
    print(f"    Weights: {total} total, {nonzero} nonzero")

    test_inputs = [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([7, 7, 7, 7, 7, 7]),
        np.array([9, 0, 5, 2, 8, 1]),
    ]

    for tokens in test_inputs:
        result = model.run(tokens)
        expected = tokens[::-1]
        check(
            f"reverse({tokens.tolist()}) -> {result.tolist()}",
            np.array_equal(expected, result),
        )

    X = model.encode(test_inputs[0])
    X_out, attentions = model.forward(X)
    attn = attentions[0]
    expected_attn = np.zeros((SEQ_LEN, SEQ_LEN))
    for i in range(SEQ_LEN):
        expected_attn[i, SEQ_LEN - 1 - i] = 1.0
    check(
        "attention pattern is reversal permutation",
        np.allclose(attn, expected_attn, atol=1e-3),
    )

    print("\n  Program: CIRCULAR RIGHT SHIFT")
    print("    RASP: sel = select(indices, (indices-1)%n, ==)")
    print("          shifted = aggregate(sel, tokens)")
    print("    Compiled: W_Q[pos_i] = one_hot((i-1)%N)")
    print()

    c = RASPCompiler(seq_len=SEQ_LEN, vocab_size=VOCAB)
    idx = c.indices(); tok = c.tokens()
    shifted = c.map(idx, lambda i, n: (i - 1) % n)
    sel = c.select(keys=idx, queries=shifted)
    c.aggregate(sel, tok)
    model = c.compile()

    shift_inputs = [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([7, 8, 9, 0, 1, 2]),
    ]

    for tokens in shift_inputs:
        result = model.run(tokens)
        expected = np.roll(tokens, 1)
        check(
            f"shift({tokens.tolist()}) -> {result.tolist()}",
            np.array_equal(expected, result),
        )

    print("\n  Program: BROADCAST FIRST TOKEN")
    print("    RASP: sel = select(indices, 0, ==)")
    print("          broadcast = aggregate(sel, tokens)")
    print("    Compiled: W_Q[bias] = one_hot(0) (constant query)")
    print()

    c = RASPCompiler(seq_len=SEQ_LEN, vocab_size=VOCAB)
    idx = c.indices(); tok = c.tokens()
    const_0 = c.constant(0)
    sel = c.select(keys=idx, queries=const_0)
    c.aggregate(sel, tok)
    model = c.compile()

    broadcast_inputs = [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([7, 2, 7, 2, 7, 2]),
        np.array([0, 9, 8, 7, 6, 5]),
    ]

    for tokens in broadcast_inputs:
        result = model.run(tokens)
        expected = np.full(SEQ_LEN, tokens[0])
        check(
            f"broadcast({tokens.tolist()}) -> {result.tolist()}",
            np.array_equal(expected, result),
        )


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE 2: FOL RULES -> UNIVERSAL LOOPED TRANSFORMER
# ════════════════════════════════════════════════════════════════════════════

def validate_fol():
    print(f"\n{SEP}")
    print("  PIPELINE 2: FOL Rules -> Universal Looped Transformer")
    print(f"{SEP}")

    from embedded_programs.compiled_models.reasoning.fol import (
        UniversalFOLTransformer,
        ENTITIES,
        BINARY_RELATIONS,
        encode_kb,
        extract_facts,
        symbolic_forward_chain,
    )

    model = UniversalFOLTransformer()
    total, nonzero = model.param_count()
    print(f"\n    Architecture: 1 shared block (1 MLP + 2 attn heads), looped to fixpoint")
    print(f"    Weights: {total} total, {nonzero} nonzero")

    print("\n  Rules compiled into shared block:")
    print("    MLP:  Engineer->Certified, Manager->Certified, Certified->Employee,")
    print("          Employee->Insured, Researcher->Analyst, Analyst->Expert,")
    print("          Employee AND Expert->Candidate, Mentors->Oversees")
    print("    Head1: Oversees(x,y) AND Oversees(y,z) -> Oversees(x,z)")
    print("    Head2: EXISTS y. Oversees(x,y) AND Expert(y) -> KnowsExpert(x)")

    test_cases = [
        {
            "name": "Standard KB (3-hop mentoring chain)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": ["Engineer", "Researcher"],
                "Carlos": ["Engineer", "Researcher"],
                "Diana": ["Manager", "Director"],
                "Ethan": ["Manager", "Director"],
            },
            "binary": [("Alice", "Bob"), ("Bob", "Carlos"), ("Carlos", "Diana")],
        },
        {
            "name": "Extended chain (4-hop: Alice->Bob->Carlos->Diana->Ethan)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": ["Engineer", "Researcher"],
                "Carlos": ["Engineer", "Researcher"],
                "Diana": ["Manager", "Director"],
                "Ethan": ["Manager", "Director"],
            },
            "binary": [
                ("Alice", "Bob"),
                ("Bob", "Carlos"),
                ("Carlos", "Diana"),
                ("Diana", "Ethan"),
            ],
        },
        {
            "name": "Minimal KB (single entity, no relations)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": [],
                "Carlos": [],
                "Diana": [],
                "Ethan": [],
            },
            "binary": [],
        },
    ]

    for tc in test_cases:
        print(f"\n  Test: {tc['name']}")

        X = encode_kb(tc["unary"], tc["binary"])
        X_out, _, logs = model.forward(X)
        comp_unary, comp_binary = extract_facts(X_out)

        sym_unary, sym_binary, sym_rounds = symbolic_forward_chain(
            tc["unary"], tc["binary"]
        )

        unary_match = all(
            comp_unary.get(e, set()) == sym_unary.get(e, set())
            for e in ENTITIES.values()
        )
        binary_match = all(
            comp_binary.get(r, set()) == sym_binary.get(r, set())
            for r in BINARY_RELATIONS
        )

        print(f"    Compiled: {len(logs)} iterations to fixpoint")
        print(f"    Symbolic: {sym_rounds} rounds")
        check(f"unary facts match", unary_match)
        check(f"binary relations match", binary_match)

        if not unary_match:
            for e in ENTITIES.values():
                diff = sym_unary.get(e, set()) - comp_unary.get(e, set())
                if diff:
                    print(f"      Missing for {e}: {diff}")

        total_derived = sum(log["n_new"] for log in logs)
        print(f"    Facts derived: {total_derived}")


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE 3: KINEMATIC EQUATIONS -> UNIVERSAL LOOPED TRANSFORMER
# ════════════════════════════════════════════════════════════════════════════

def validate_kinematics():
    print(f"\n{SEP}")
    print("  PIPELINE 3: Kinematic Equations -> Universal Looped Transformer")
    print(f"{SEP}")

    from embedded_programs.compiled_models.kinematics.kinematics import (
        LoopedKinematicTransformer,
        kinematics_ground_truth,
        OUT_V1,
        OUT_DX1,
        OUT_V1SQ,
        OUT_V2,
        OUT_DX2,
        OUT_DX_TOTAL,
    )

    model = LoopedKinematicTransformer()
    total, nonzero = model.param_count()
    print(f"\n    Architecture: 1 shared MLP block (quadratic activations), looped to fixpoint")
    print(f"    Weights: {total} total, {nonzero} nonzero")
    print(f"    Quadratic hidden units: {model._compiled.d_hidden_quad}")

    print("\n  Equations compiled into shared block:")
    print("    Eq1: v  = v0 + a*t          (linear routing + product)")
    print("    Eq2: dx = v0*t + 0.5*a*t^2  (products via polarization)")
    print("    Eq3: v^2 = v0^2 + 2*a*dx    (energy relation)")
    print("    Eq4: dx = 0.5*(v0+v)*t      (verification path)")

    print("\n  Multiplication via polarization identity:")
    print("    a*b = ((a+b)^2 - (a-b)^2) / 4")
    print("    Each product uses 2 quadratic hidden units")

    test_cases = [
        (0, 9.81, 3, 0, 0, "Free fall 3s"),
        (10, -2, 5, 0, 0, "Braking"),
        (20, 0, 4, 0, 0, "Constant velocity"),
        (5, 3, 2, 0, 0, "Simple acceleration"),
        (0, 5, 4, 3, 3, "Two-phase accel"),
        (10, 6, 3, 4, 2, "Two-phase general"),
        (0, 10, 5, 0, 3, "Accel then coast"),
        (15, 2, 3, -5, 2, "Accel then decel"),
        (0, 0, 5, 0, 0, "Stationary"),
        (50, 0, 3, 10, 2, "Coast then accel"),
    ]

    print(f"\n  {'Test':<25s} {'v1':>8s} {'dx1':>8s} {'v2':>8s} {'dx_tot':>8s} {'Iters':>5s}")
    print(f"  {SUBSEP}")

    for v0, a1, t1, a2, t2, desc in test_cases:
        x, iters = model.forward(v0, a1, t1, a2, t2)
        truth = kinematics_ground_truth(v0, a1, t1, a2, t2)

        checks_single = [
            abs(x[OUT_V1] - truth["v1"]) < 1e-6,
            abs(x[OUT_DX1] - truth["dx1"]) < 1e-6,
        ]
        checks_two = []
        if t2 != 0:
            checks_two = [
                abs(x[OUT_V2] - truth["v2"]) < 1e-6,
                abs(x[OUT_DX_TOTAL] - truth["dx_total"]) < 1e-6,
            ]

        ok = all(checks_single + checks_two)
        v2_str = f"{x[OUT_V2]:8.2f}" if t2 != 0 else "     n/a"
        dxt_str = f"{x[OUT_DX_TOTAL]:8.2f}" if t2 != 0 else "     n/a"
        print(f"  {desc:<25s} {x[OUT_V1]:8.2f} {x[OUT_DX1]:8.2f} {v2_str} {dxt_str} {iters:5d}")
        check(desc, ok)

    print("\n  Equation 3 cross-check: v^2 = v0^2 + 2*a*dx")
    eq3_cases = [
        (0, 9.81, 3, "Free fall"),
        (10, 5, 4, "Accelerating"),
        (5, 3, 2, "Simple"),
        (20, -3, 4, "Decelerating"),
    ]
    for v0, a, t, desc in eq3_cases:
        x, _ = model.forward(v0, a, t)
        v1_sq_direct = x[OUT_V1SQ]
        v1_sq_from_eq3 = v0**2 + 2 * a * x[OUT_DX1]
        check(
            f"Eq3 {desc}: v1^2={v1_sq_direct:.4f} vs v0^2+2a*dx={v1_sq_from_eq3:.4f}",
            abs(v1_sq_direct - v1_sq_from_eq3) < 1e-6,
        )


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(SEP)
    print("  COMPILATION PIPELINE VALIDATION")
    print("  Program -> Compiler -> Weights -> Verify against symbolic execution")
    print(SEP)

    print("""
  Three pipelines, one principle:
    Symbolic program + analytical compilation = exact transformer execution

  Pipeline 1: RASP   -> Fixed-depth transformer   (sequence permutations)
  Pipeline 2: FOL    -> Universal looped transformer (first-order logic)
  Pipeline 3: Kinem. -> Universal looped transformer (physics equations)

  RASP compiles to fixed layers (bounded depth).
  ALTA-style compilation targets looped/universal transformers (unbounded depth).
  Both use named residual stream dimensions and sparse analytical weights.
""")

    validate_rasp()
    validate_fol()
    validate_kinematics()

    print(f"\n{SEP}")
    print("  RESULTS")
    print(SEP)
    print(f"\n  Passed: {passed}")
    print(f"  Failed: {failed}")
    total = passed + failed
    if failed == 0:
        print(f"\n  ALL {total} CHECKS PASSED")
    else:
        print(f"\n  {failed}/{total} CHECKS FAILED")
    print()

    sys.exit(0 if failed == 0 else 1)
