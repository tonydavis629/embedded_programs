"""
Demonstrate the RASP and ALTA compilers.

Shows the full pipeline:
    1. Define a program declaratively
    2. Compile it to transformer weights
    3. Run the compiled model
    4. Verify against symbolic ground truth
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from embedded_programs.compilers.rasp import RASPCompiler
from embedded_programs.compilers.alta import ALTAProgram

SEP = "=" * 76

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
# RASP COMPILER DEMOS
# ════════════════════════════════════════════════════════════════════════════

def demo_rasp_reverse():
    print(f"\n  Program: REVERSE")
    print(f"    compiler.map(indices, lambda i, n: n - 1 - i)")
    print(f"    compiler.select(keys=indices, queries=reversed)")
    print(f"    compiler.aggregate(sel, tokens)\n")

    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    rev = c.map(indices, lambda i, n: n - 1 - i)
    sel = c.select(keys=indices, queries=rev)
    c.aggregate(sel, tokens)
    model = c.compile()

    total, nonzero = model.param_summary()
    print(f"    Compiled: d_model={model.d_model}, {nonzero} nonzero / {total} total params")

    for arr in [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
        np.array([7, 7, 7, 7, 7, 7]),
    ]:
        result = model.run(arr)
        expected = arr[::-1]
        check(f"{arr.tolist()} -> {result.tolist()}", np.array_equal(result, expected))


def demo_rasp_shift():
    print(f"\n  Program: CIRCULAR RIGHT SHIFT")
    print(f"    compiler.map(indices, lambda i, n: (i - 1) % n)")
    print(f"    compiler.select(keys=indices, queries=shifted)")
    print(f"    compiler.aggregate(sel, tokens)\n")

    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    shifted = c.map(indices, lambda i, n: (i - 1) % n)
    sel = c.select(keys=indices, queries=shifted)
    c.aggregate(sel, tokens)
    model = c.compile()

    for arr in [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
    ]:
        result = model.run(arr)
        expected = np.roll(arr, 1)
        check(f"{arr.tolist()} -> {result.tolist()}", np.array_equal(result, expected))


def demo_rasp_broadcast():
    print(f"\n  Program: BROADCAST FIRST TOKEN")
    print(f"    compiler.constant(0)")
    print(f"    compiler.select(keys=indices, queries=const_0)")
    print(f"    compiler.aggregate(sel, tokens)\n")

    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    const_0 = c.constant(0)
    sel = c.select(keys=indices, queries=const_0)
    c.aggregate(sel, tokens)
    model = c.compile()

    for arr in [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([7, 2, 7, 2, 7, 2]),
    ]:
        result = model.run(arr)
        expected = np.full(6, arr[0])
        check(f"{arr.tolist()} -> {result.tolist()}", np.array_equal(result, expected))


def demo_rasp_left_shift():
    print(f"\n  Program: CIRCULAR LEFT SHIFT (new program)")
    print(f"    compiler.map(indices, lambda i, n: (i + 1) % n)\n")

    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    shifted = c.map(indices, lambda i, n: (i + 1) % n)
    sel = c.select(keys=indices, queries=shifted)
    c.aggregate(sel, tokens)
    model = c.compile()

    for arr in [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
    ]:
        result = model.run(arr)
        expected = np.roll(arr, -1)
        check(f"{arr.tolist()} -> {result.tolist()}", np.array_equal(result, expected))


def demo_rasp_sort_key():
    print(f"\n  Program: COPY POSITION 2 (broadcast arbitrary position)")
    print(f"    compiler.constant(2)\n")

    c = RASPCompiler(seq_len=6, vocab_size=10)
    indices = c.indices()
    tokens = c.tokens()
    const_2 = c.constant(2)
    sel = c.select(keys=indices, queries=const_2)
    c.aggregate(sel, tokens)
    model = c.compile()

    for arr in [
        np.array([3, 1, 4, 1, 5, 9]),
        np.array([0, 1, 2, 3, 4, 5]),
    ]:
        result = model.run(arr)
        expected = np.full(6, arr[2])
        check(f"{arr.tolist()} -> {result.tolist()}", np.array_equal(result, expected))


# ════════════════════════════════════════════════════════════════════════════
# ALTA COMPILER DEMOS
# ════════════════════════════════════════════════════════════════════════════

def symbolic_forward_chain(unary_facts, binary_facts, rules, conjunctions,
                           relation_copies, transitives, existentials):
    """Generic symbolic forward chainer for verification."""
    unary = {}
    for entity in unary_facts:
        unary[entity] = set(unary_facts.get(entity, []))

    relations = {}
    for src, rel, tgt in binary_facts:
        relations.setdefault(rel, set()).add((src, tgt))
    for rel in relation_copies:
        relations.setdefault(rel[1], set())
    for rel in transitives:
        relations.setdefault(rel, set())

    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1

        for entity in unary:
            for ant, con in rules:
                if ant in unary[entity] and con not in unary[entity]:
                    unary[entity].add(con)
                    changed = True
            for ants, con in conjunctions:
                if all(a in unary[entity] for a in ants) and con not in unary[entity]:
                    unary[entity].add(con)
                    changed = True

        for src_rel, tgt_rel in relation_copies:
            for pair in list(relations.get(src_rel, set())):
                if pair not in relations.get(tgt_rel, set()):
                    relations.setdefault(tgt_rel, set()).add(pair)
                    changed = True

        for rel in transitives:
            new_edges = set()
            existing = relations.get(rel, set())
            for (x, y) in existing:
                for (y2, z) in existing:
                    if y == y2 and (x, z) not in existing:
                        new_edges.add((x, z))
            if new_edges:
                relations[rel] |= new_edges
                changed = True

        for rel, req_pred, impl_pred in existentials:
            for entity in unary:
                if impl_pred not in unary[entity]:
                    for (x, y) in relations.get(rel, set()):
                        if x == entity and req_pred in unary.get(y, set()):
                            unary[entity].add(impl_pred)
                            changed = True
                            break

    return unary, relations, rounds


def demo_alta_fol():
    print(f"\n  Program: FIRST-ORDER LOGIC (professional knowledge base)")
    print(f"    8 implication rules + 1 conjunction + 1 relation copy")
    print(f"    1 transitive closure head + 1 existential head\n")

    entities = ["Alice", "Bob", "Carlos", "Diana", "Ethan"]

    program = ALTAProgram(entities)
    program.unary(
        "Engineer", "Manager", "Researcher", "Director",
        "Certified", "Employee", "Insured",
        "Analyst", "Expert",
        "Candidate",
        "KnowsExpert",
    )
    program.relation("Mentors", "Oversees")

    program.implication("Engineer", "Certified")
    program.implication("Manager", "Certified")
    program.implication("Certified", "Employee")
    program.implication("Employee", "Insured")
    program.implication("Researcher", "Analyst")
    program.implication("Analyst", "Expert")
    program.conjunction(["Employee", "Expert"], "Candidate")
    program.relation_copy("Mentors", "Oversees")
    program.transitive_closure("Oversees")
    program.existential("Oversees", "Expert", "KnowsExpert")

    model = program.compile()
    total, nonzero = model.param_count()
    print(f"    Compiled: d_model={model.d_model}, {nonzero} nonzero / {total} total params")
    print(f"    Attention heads: {len(model.attention_heads)}")

    test_cases = [
        {
            "name": "Standard KB (3-hop chain)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": ["Engineer", "Researcher"],
                "Carlos": ["Engineer", "Researcher"],
                "Diana": ["Manager", "Director"],
                "Ethan": ["Manager", "Director"],
            },
            "binary": [
                ("Alice", "Mentors", "Bob"),
                ("Bob", "Mentors", "Carlos"),
                ("Carlos", "Mentors", "Diana"),
            ],
        },
        {
            "name": "Extended chain (4-hop)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": ["Engineer", "Researcher"],
                "Carlos": ["Engineer", "Researcher"],
                "Diana": ["Manager", "Director"],
                "Ethan": ["Manager", "Director"],
            },
            "binary": [
                ("Alice", "Mentors", "Bob"),
                ("Bob", "Mentors", "Carlos"),
                ("Carlos", "Mentors", "Diana"),
                ("Diana", "Mentors", "Ethan"),
            ],
        },
        {
            "name": "Minimal KB (single entity)",
            "unary": {
                "Alice": ["Engineer", "Researcher"],
                "Bob": [], "Carlos": [], "Diana": [], "Ethan": [],
            },
            "binary": [],
        },
    ]

    for tc in test_cases:
        print(f"\n  Test: {tc['name']}")

        ent_idx = {name: i for i, name in enumerate(entities)}
        pred_idx = {name: i for i, name in enumerate([
            "Engineer", "Manager", "Researcher", "Director",
            "Certified", "Employee", "Insured",
            "Analyst", "Expert", "Candidate", "KnowsExpert",
        ])}
        n_unary = len(pred_idx)
        n_rel = 2
        N = len(entities)
        d_model = N + n_unary + n_rel * N

        X = np.zeros((N, d_model))
        for i in range(N):
            X[i, i] = 1.0
        for entity_name, preds in tc["unary"].items():
            ei = ent_idx[entity_name]
            for pred in preds:
                X[ei, N + pred_idx[pred]] = 1.0
        rel_bases = {"Mentors": N + n_unary, "Oversees": N + n_unary + N}
        for src, rel, tgt in tc["binary"]:
            X[ent_idx[src], rel_bases[rel] + ent_idx[tgt]] = 1.0

        X_out, _, logs = model.forward(X)

        sym_unary, sym_binary, sym_rounds = symbolic_forward_chain(
            tc["unary"],
            tc["binary"],
            rules=[
                ("Engineer", "Certified"), ("Manager", "Certified"),
                ("Certified", "Employee"), ("Employee", "Insured"),
                ("Researcher", "Analyst"), ("Analyst", "Expert"),
            ],
            conjunctions=[(["Employee", "Expert"], "Candidate")],
            relation_copies=[("Mentors", "Oversees")],
            transitives=["Oversees"],
            existentials=[("Oversees", "Expert", "KnowsExpert")],
        )

        comp_unary = {}
        for i, name in enumerate(entities):
            preds = set()
            for pi, pname in enumerate(pred_idx):
                if X_out[i, N + pi] > 0.5:
                    preds.add(pname)
            comp_unary[name] = preds

        comp_binary = {"Mentors": set(), "Oversees": set()}
        for i, src in enumerate(entities):
            for j, tgt in enumerate(entities):
                for rel, base in rel_bases.items():
                    if X_out[i, base + j] > 0.5:
                        comp_binary[rel].add((src, tgt))

        unary_ok = all(comp_unary[e] == sym_unary[e] for e in entities)
        binary_ok = all(
            comp_binary.get(r, set()) == sym_binary.get(r, set())
            for r in ["Mentors", "Oversees"]
        )

        check(f"unary facts ({len(logs)} iterations)", unary_ok)
        check(f"binary relations", binary_ok)

        if not unary_ok:
            for e in entities:
                missing = sym_unary[e] - comp_unary[e]
                extra = comp_unary[e] - sym_unary[e]
                if missing:
                    print(f"      {e} missing: {missing}")
                if extra:
                    print(f"      {e} extra: {extra}")


def demo_alta_custom():
    print(f"\n  Program: CUSTOM HIERARCHY (new program, not hand-coded)")
    print(f"    Entities: [W, X, Y, Z]")
    print(f"    Rules: Leader->Authority, Authority->Access")
    print(f"    Transitive: Reports relation\n")

    program = ALTAProgram(["W", "X", "Y", "Z"])
    program.unary("Leader", "Authority", "Access")
    program.relation("Reports")

    program.implication("Leader", "Authority")
    program.implication("Authority", "Access")
    program.transitive_closure("Reports")

    model = program.compile()
    total, nonzero = model.param_count()
    print(f"    Compiled: d_model={model.d_model}, {nonzero} nonzero / {total} total params")

    N = 4
    n_unary = 3
    n_rel = 1
    d_model = N + n_unary + n_rel * N
    ent_idx = {"W": 0, "X": 1, "Y": 2, "Z": 3}
    pred_idx = {"Leader": 0, "Authority": 1, "Access": 2}

    X = np.zeros((N, d_model))
    for i in range(N):
        X[i, i] = 1.0
    X[ent_idx["W"], N + pred_idx["Leader"]] = 1.0
    reports_base = N + n_unary
    X[ent_idx["W"], reports_base + ent_idx["X"]] = 1.0
    X[ent_idx["X"], reports_base + ent_idx["Y"]] = 1.0
    X[ent_idx["Y"], reports_base + ent_idx["Z"]] = 1.0

    X_out, _, logs = model.forward(X, verbose=True)

    w_preds = set()
    for pi, pname in enumerate(pred_idx):
        if X_out[ent_idx["W"], N + pi] > 0.5:
            w_preds.add(pname)
    check("W has Authority", "Authority" in w_preds)
    check("W has Access", "Access" in w_preds)

    w_reports = set()
    for j, ent in enumerate(["W", "X", "Y", "Z"]):
        if X_out[ent_idx["W"], reports_base + j] > 0.5:
            w_reports.add(ent)
    check("W Reports transitively to X,Y,Z", w_reports == {"X", "Y", "Z"})


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(SEP)
    print("  COMPILER DEMO: Declarative Programs -> Transformer Weights")
    print(SEP)

    print(f"\n{'─' * 76}")
    print("  RASP COMPILER: select/aggregate -> fixed-depth transformer")
    print(f"{'─' * 76}")

    demo_rasp_reverse()
    demo_rasp_shift()
    demo_rasp_broadcast()
    demo_rasp_left_shift()
    demo_rasp_sort_key()

    print(f"\n{'─' * 76}")
    print("  ALTA COMPILER: rules/attention -> universal looped transformer")
    print(f"{'─' * 76}")

    demo_alta_fol()
    demo_alta_custom()

    print(f"\n{SEP}")
    print("  RESULTS")
    print(SEP)
    print(f"\n  Passed: {passed}")
    print(f"  Failed: {failed}")
    total_checks = passed + failed
    if failed == 0:
        print(f"\n  ALL {total_checks} CHECKS PASSED")
    else:
        print(f"\n  {failed}/{total_checks} CHECKS FAILED")
    print()

    sys.exit(0 if failed == 0 else 1)
