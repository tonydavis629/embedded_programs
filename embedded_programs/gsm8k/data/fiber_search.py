"""Answer-fiber search over text slots — the E-step of self-scaffolding EM.

Given only what ONE training row already supplies as supervision — the leaf values in
text order and that row's answer — enumerate the *fiber* ``{z : f(z) = a*}``: consume-once
tree programs over the text slots whose exact execution hits the answer. The fiber depends
only on (values, target), never on the model, so it precomputes offline.

Every member of the fiber reproduces the row's answer by construction, so no per-row test
can tell the true program from a value-coincidence hit — on that row they are
answer-indistinguishable. What a single row *can* do is quotient out redundancy:
:func:`group_extensional` partitions the raw hits into extensional classes by executing
them against each other on random leaf redraws, collapsing regroupings of one function
into one class while distinct functions separate (Schwartz–Zippel, candidate-vs-candidate).
Choosing among the surviving classes is left to corpus-level marginal likelihood during
training: a coincidence is idiosyncratic to its row, whereas the true program is the only
member a shared reader can predict from text across many rows.

The raw per-row search proposes with exact ``Fraction`` arithmetic and acceptance is
arbitrated by the compiled executor. Multi-row certification has stricter executor-native
semantics and lives in :mod:`group_fiber_search`; keeping it separate prevents the raw
cache implementation from drifting as certification evolves.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from fractions import Fraction

import torch

from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_NOP, OP_SUB
from embedded_programs.gsm8k.program.arithmetic_solver import canonicalize

_COMMUTATIVE = (OP_ADD, OP_MUL)


def _content_md5(text: str) -> str:
    """Stable non-security digest, permitted in OpenSSL FIPS environments."""
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def leaf_fractions(ms, es) -> list[Fraction]:
    """Decode ``(mantissa, exponent)`` leaf encodings to exact values."""
    return [Fraction(int(m)) * Fraction(10) ** int(e) for m, e in zip(ms, es)]


def _apply(op: int, a: Fraction, b: Fraction) -> Fraction:
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_MUL:
        return a * b
    return a / b  # caller guards b != 0


@dataclass
class FiberResult:
    programs: list[list[list[int]]]  # expression-op rows [op, left, right, tgt], text space
    visited: int
    budget_hit: bool


_ABS_BOUND = Fraction(10) ** 13     # intermediates of clean WP programs stay far below
_DEN_BOUND = 10 ** 9                # lattice division scale


def lattice_feasible(v: Fraction) -> bool:
    """Only terminating decimals within lattice range can ever verify on the exact
    executor (fixed-scale division truncates everything else), so prune the rest."""
    if abs(v) > _ABS_BOUND:
        return False
    den = v.denominator
    if den > _DEN_BOUND:
        return False
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    return den == 1


def search_fiber(values: list[Fraction], target: Fraction, *, max_depth: int = 8,
                 budget: int = 200_000, cap: int = 64) -> FiberResult:
    """Enumerate consume-once tree programs over ``values`` hitting ``target``.

    Programs are recorded only when the hit is the final op and no other scratch value
    is left unconsumed (no dead code), so each is a proper tree whose root is the
    answer; a ``T``-op tree uses ``T+1`` distinct leaves, bounding depth by ``C-1``.
    Duplicate work is cut three ways: commutative operand order is canonicalized
    (left ref < right ref), adjacent *independent* steps must be signature-sorted (each
    tree is enumerated in ~one topological order instead of factorially many), and
    lattice-infeasible values (non-terminating decimals, huge magnitudes) plus neutral
    ops (±0, ×/÷1) are pruned — they can never verify / only inflate the fiber.
    """
    C = len(values)
    max_depth = min(max_depth, max(0, C - 1))
    programs: list[list[list[int]]] = []
    seen: set = set()
    state = {"visited": 0, "budget_hit": False}
    # leaf sig (-1, slot) vs op sig (op>=0, sigA, sigB): first element always int, so
    # the commutative canonical-order comparison never mixes types.
    leaf_sigs = {i: (-1, i) for i in range(C)}
    zero, one = Fraction(0), Fraction(1)

    def dfs(items, rows, sigs, n_open, depth, prev_sig, prev_ref):
        if depth >= max_depth or state["budget_hit"] or len(programs) >= cap:
            return
        n = len(items)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                (va, ra), (vb, rb) = items[i], items[j]
                for op in (OP_ADD, OP_SUB, OP_MUL, OP_DIV):
                    if op in _COMMUTATIVE and ra > rb:
                        continue
                    if op == OP_DIV and vb == 0:
                        continue
                    # neutral SCRATCH ops are junk (composed ±0/×1 wrappers); neutral
                    # LEAF operands stay — real equations do multiply by a "1" mention.
                    if op in (OP_ADD, OP_SUB) and vb == zero and rb >= C:
                        continue
                    if op == OP_ADD and va == zero and ra >= C:
                        continue
                    if op in (OP_MUL, OP_DIV) and vb == one and rb >= C:
                        continue
                    if op == OP_MUL and va == one and ra >= C:
                        continue
                    state["visited"] += 1
                    if state["visited"] > budget:
                        state["budget_hit"] = True
                        return
                    v = _apply(op, va, vb)
                    if not lattice_feasible(v):
                        continue
                    new_ref = C + depth
                    a_sig, b_sig = sigs[ra], sigs[rb]
                    if op in _COMMUTATIVE and b_sig < a_sig:
                        a_sig, b_sig = b_sig, a_sig
                    sig = (op, a_sig, b_sig)
                    # canonical topological order: an op independent of its predecessor
                    # (does not consume it) must not have a smaller signature.
                    if prev_sig is not None and ra != prev_ref and rb != prev_ref \
                            and sig < prev_sig:
                        continue
                    row = [op, ra, rb, new_ref]
                    open_after = n_open - (ra >= C) - (rb >= C) + 1
                    if v == target and open_after == 1 and sig not in seen:
                        seen.add(sig)
                        if len(programs) < cap:
                            programs.append(rows + [row])
                    rest = [items[k] for k in range(n) if k not in (i, j)]
                    dfs(rest + [(v, new_ref)], rows + [row], {**sigs, new_ref: sig},
                        open_after, depth + 1, sig, new_ref)

    dfs([(v, i) for i, v in enumerate(values)], [], leaf_sigs, 0, 0, None, None)
    return FiberResult(programs=programs, visited=state["visited"],
                       budget_hit=state["budget_hit"])


def execute_programs(solver, ms, es, num_operands, programs):
    """Batched exact execution of ``programs`` on ONE value set — canonical
    ``(m, e, status)`` tensors, one row per program (shared tensor packing)."""
    N, S = len(programs), solver.max_ops
    expr = torch.full((N, S, 4), -1, dtype=torch.long)  # [-1,...] rows are OP_NOP padding
    for k, prog in enumerate(programs):
        for t, row in enumerate(prog):
            expr[k, t] = torch.tensor(row, dtype=torch.long)
    m = ms.to(torch.long).expand(N, -1)
    e = es.to(torch.long).expand(N, -1)
    n = torch.full((N,), int(num_operands), dtype=torch.long)
    rm, re_, status = solver.solve_program(m, e, expr, n)
    cm, ce = canonicalize(rm, re_)
    return cm, ce, status


def verify_programs(solver, ms, es, num_operands, programs, tgt_m, tgt_e) -> list[bool]:
    """Exact-executor verdict per candidate: valid program AND canonical value == target."""
    if not programs:
        return []
    N = len(programs)
    cm, ce, status = execute_programs(solver, ms, es, num_operands, programs)
    gm, ge = canonicalize(tgt_m.to(torch.long).expand(N), tgt_e.to(torch.long).expand(N))
    return ((status == 0) & (cm == gm) & (ce == ge)).tolist()


# ---- extensional classes: single-sample, label-free certification machinery --------------
#
# Group the raw hits of ONE row by output agreement with each other on random leaf
# redraws: no answers consulted, no second sample, no family linkage. Regroupings of one
# function collapse into one class; value-coincidence hits separate (Schwartz–Zippel,
# candidate-vs-candidate). This quotients the fiber; it does not rank the classes.


def probe_value_sets(input_vals, input_exps, C: int, key: str, *, k: int = 4,
                     lo: int = 1, hi: int = 999) -> list[tuple[list[int], list[int]]]:
    """``k`` label-free probe value draws for extensional grouping of one row's hits.

    Slots tied at the prompt-visible base values (equal ``(m, e)`` pair) are redrawn
    JOINTLY — the sample itself cannot distinguish them, so programs differing only in
    which tied slot they read must stay one class (disambiguation is the reader's job,
    not certification's). Draws are uniform ints in ``[lo, hi]`` (the generator's
    surface range, exponent 0), seeded by the row's content key via md5 — deterministic
    across runs and processes. Uses only prompt-visible facts, never the answer.
    """
    base = [(int(input_vals[i]), int(input_exps[i])) for i in range(C)]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, me in enumerate(base):
        groups.setdefault(me, []).append(i)
    rng = random.Random(
        int(_content_md5(f"{key}|probes")[:16], 16))
    sets = []
    for _ in range(k):
        vals = [0] * C
        for slots in groups.values():          # insertion order = first-appearance order
            v = rng.randint(lo, hi)
            for i in slots:
                vals[i] = v
        sets.append((vals, [0] * C))
    return sets


_BOT = ("bot",)   # any status != 0 collapses to ⊥; ⊥ matches only ⊥


def group_extensional(solver, programs, C: int, probe_sets) -> tuple[list[int], int]:
    """Partition ``programs`` into extensional classes by JOINT output agreement on the
    probe sets (answers never consulted). Class key = per-probe canonical ``(m, e)``,
    with any non-zero executor status collapsed to ⊥. Returns ``(class_of, n_classes)``
    with class ids in first-occurrence order over the given program order.
    """
    if not programs:
        return [], 0
    W = solver.n_slots - solver.max_ops
    keys = [() for _ in programs]
    for vals, exps in probe_sets:
        ms = torch.tensor([list(vals) + [0] * (W - len(vals))], dtype=torch.long)
        es = torch.tensor([list(exps) + [0] * (W - len(exps))], dtype=torch.long)
        cm, ce, status = execute_programs(solver, ms, es, C, programs)
        for i in range(len(programs)):
            out = _BOT if int(status[i]) != 0 else (int(cm[i]), int(ce[i]))
            keys[i] = keys[i] + (out,)
    ids: dict = {}
    class_of = [ids.setdefault(kk, len(ids)) for kk in keys]
    return class_of, len(ids)


def label_fiber(solver, programs, C: int, probe_sets, *, mode: str = "none",
                store_cap: int = 64, budget_hit: bool = False) -> dict:
    """T1 labeling of one row's verified raw hits — grouping, storage policy, and
    singleton certification. No answers, no family, no model.

    ``mode="none"``: store every class, round-robin (one member per class per round,
    classes and members ordered by ``(len, signature)``) up to ``store_cap`` — wide
    fibers keep distinct FUNCTIONS, not 30 regroupings of the shortest one.
    ``mode="single_class"``: store only when ALL hits collapse to one class AND the
    search completed (``budget_hit`` False) — then the answer determines the function
    within depth, so the row is singleton-certified.
    """
    if not programs:
        return {"programs": [], "class_of": [], "n_classes": 0, "singleton": False}
    class_of, n_classes = group_extensional(solver, programs, C, probe_sets)
    singleton = n_classes == 1 and not budget_hit
    if mode == "single_class" and not singleton:
        return {"programs": [], "class_of": [], "n_classes": n_classes, "singleton": False}
    members: dict[int, list] = {}
    for p, c in zip(programs, class_of):
        members.setdefault(c, []).append(p)
    for c in members:
        members[c].sort(key=lambda p: (len(p), program_signature(p, C)))
    order = sorted(members, key=lambda c: (len(members[c][0]),
                                           program_signature(members[c][0], C)))
    remap = {c: i for i, c in enumerate(order)}
    stored, stored_cls, rnd = [], [], 0
    while len(stored) < store_cap:
        row = [(c, members[c][rnd]) for c in order if rnd < len(members[c])]
        if not row:
            break
        for c, p in row[: store_cap - len(stored)]:
            stored.append(p)
            stored_cls.append(remap[c])
        rnd += 1
    return {"programs": stored, "class_of": stored_cls, "n_classes": n_classes,
            "singleton": singleton}


def fiber_to_sample(program, *, num_candidates, input_vals, input_exps, out_m, out_e,
                    max_ops) -> dict:
    """Wrap one fiber program as a pseudo solver sample for :func:`parallel_targets`
    (identity permutation — fiber refs are already in text space)."""
    expression_ops = [[OP_NOP, -1, -1, -1] for _ in range(max_ops)]
    for t, row in enumerate(program):
        expression_ops[t] = [int(x) for x in row]
    return {
        "expression_ops": expression_ops,
        "operand_permutation": list(range(num_candidates)),
        "num_operands": int(num_candidates),
        "num_ops": len(program),
        "input_vals": [int(v) for v in input_vals],
        "input_exponents": [int(v) for v in input_exps],
        "output_mantissa": int(out_m),
        "output_exponent": int(out_e),
        "solver_eligible": 1,
    }


def program_signature(rows, num_candidates: int):
    """Order-invariant tree signature of an expression-op row list (leaf ``(-1, slot)``,
    node ``(op, sigA, sigB)`` with commutative operands sorted) — the same canonical form
    :func:`search_fiber` dedupes on, so reference programs can be membership-checked
    against a searched fiber."""
    sigs = {i: (-1, i) for i in range(num_candidates)}
    sig = None
    for op, left, right, tgt in rows:
        if op == OP_NOP:
            break
        a, b = sigs[left], sigs[right]
        if op in _COMMUTATIVE and b < a:
            a, b = b, a
        sig = (op, a, b)
        sigs[tgt] = sig
    return sig


def row_fiber_key(sample: dict) -> str:
    """Content-addressed fiber key of ONE materialized row: exactly the search inputs
    (ordered slot values + answer), nothing else. Rows with equal keys have identical
    fibers by construction, so caches dedupe on it for free — and it carries no family
    information (no question text, no base-record identity, no base-vs-augment
    provenance). It is the ONLY fiber key: two rows of one latent program are linkable
    through nothing but their content, so no stage can know they are related."""
    C = int(sample["num_operands"])
    raw = repr(([int(v) for v in sample["input_vals"][:C]],
                [int(v) for v in sample["input_exponents"][:C]], C,
                int(sample["output_mantissa"]), int(sample["output_exponent"])))
    return _content_md5(raw)


__all__ = ["FiberResult", "search_fiber", "execute_programs",
           "verify_programs", "probe_value_sets", "group_extensional",
           "label_fiber", "fiber_to_sample", "leaf_fractions", "program_signature",
           "row_fiber_key"]
