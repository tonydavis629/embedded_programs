"""Extensional class grouping (T1) — the model-free, label-free half of single-sample
certification.

Raw fiber hits are executed on k random leaf-value redraws and grouped by joint output
agreement WITH EACH OTHER (answers never consulted): regroupings of one function
(`(a+b)+c` vs `a+(b+c)`) collapse into one class, genuinely different functions that
collide only at the base values (`2+2` vs `2*2`) separate. Slots that are equal at the
prompt-visible base values are redrawn jointly (the sample itself cannot distinguish
them, so the class keeps both bindings).
"""
from __future__ import annotations

from fractions import Fraction

import torch

from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_SUB
from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.data.fiber_search import (
    group_extensional,
    probe_value_sets,
    search_fiber,
)

MAX_OPERANDS, MAX_OPS = 6, 4
SOLVER = ArithmeticSolver.from_operands(MAX_OPERANDS, MAX_OPS)


def _search(vals, target, **kw):
    return search_fiber([Fraction(v) for v in vals], Fraction(target), **kw)


def _probes(vals, key="k", k=4):
    return probe_value_sets(vals, [0] * len(vals), len(vals), key, k=k)


# ---- probe draws -------------------------------------------------------------------------

def test_probe_draws_tie_equal_base_values_jointly():
    sets = _probes([3, 3, 5], k=6)
    assert len(sets) == 6
    for vals, exps in sets:
        assert vals[0] == vals[1]            # tied at base -> one joint redraw
        assert all(1 <= v <= 999 for v in vals) and exps == [0, 0, 0]
    assert any(v[0] != v[2] for v, _ in sets)  # distinct base values draw independently


def test_probe_ties_are_on_the_me_pair_not_the_mantissa():
    # (25, -1) = 2.5 vs (25, 0) = 25: same mantissa, different value -> NOT tied.
    sets = probe_value_sets([25, 25], [-1, 0], 2, "k", k=8)
    assert any(vals[0] != vals[1] for vals, _ in sets)


def test_probe_draws_deterministic_by_key():
    assert _probes([3, 5, 7], key="a") == _probes([3, 5, 7], key="a")
    assert _probes([3, 5, 7], key="a") != _probes([3, 5, 7], key="b")


# ---- extensional grouping ----------------------------------------------------------------

def test_tied_draws_keep_add_vs_mul_separate():
    # [2,2] -> 4: x+x and x*x both hit at base; on a joint redraw v they give 2v vs v^2.
    res = _search([2, 2], 4)
    ops = {p[0][0] for p in res.programs}
    assert {OP_ADD, OP_MUL} <= ops
    cls_of, n_classes = group_extensional(SOLVER, res.programs, 2, _probes([2, 2]))
    add_cls = {c for p, c in zip(res.programs, cls_of) if p[0][0] == OP_ADD}
    mul_cls = {c for p, c in zip(res.programs, cls_of) if p[0][0] == OP_MUL}
    assert add_cls.isdisjoint(mul_cls) and n_classes >= 2


def test_equal_value_slot_programs_merge_into_one_class():
    # [3,3,5] -> 8: slot-0+slot-2 and slot-1+slot-2 are one function under tied draws.
    res = _search([3, 3, 5], 8)
    slot_progs = [p for p in res.programs
                  if len(p) == 1 and p[0][0] == OP_ADD and p[0][2] == 2]
    assert len(slot_progs) == 2                       # both bindings found
    cls_of, _ = group_extensional(SOLVER, res.programs, 3, _probes([3, 3, 5]))
    by_prog = {tuple(map(tuple, p)): c for p, c in zip(res.programs, cls_of)}
    assert by_prog[tuple(map(tuple, slot_progs[0]))] == by_prog[tuple(map(tuple, slot_progs[1]))]


def test_regroupings_of_one_function_collapse():
    # [2,3,4,10] -> 9: (2+3)+4 and 2+(3+4) are distinct trees, one function.
    res = _search([2, 3, 4, 10], 9)
    adds = [p for p in res.programs if all(r[0] == OP_ADD for r in p) and len(p) == 2]
    assert len(adds) >= 2
    cls_of, _ = group_extensional(SOLVER, res.programs, 4, _probes([2, 3, 4, 10]))
    by_prog = {tuple(map(tuple, p)): c for p, c in zip(res.programs, cls_of)}
    assert len({by_prog[tuple(map(tuple, p))] for p in adds}) == 1


def test_bottom_matches_only_bottom():
    # [6,1] -> 6: a*b and a/b agree wherever b in {1}; explicit probes separate them via
    # a bottom (division by zero) that the MUL row survives with a REAL value 0.
    progs = [[[OP_MUL, 0, 1, 2]], [[OP_DIV, 0, 1, 2]]]
    probe_sets = [([5, 1], [0, 0]), ([7, 0], [0, 0])]
    cls_of, n_classes = group_extensional(SOLVER, progs, 2, probe_sets)
    assert n_classes == 2 and cls_of[0] != cls_of[1]


def test_bottom_groups_with_bottom():
    # a/c + b/c vs (a+b)/c: equal wherever both are defined and exact; both bottom at c=0.
    progs = [
        [[OP_DIV, 0, 2, 3], [OP_DIV, 1, 2, 4], [OP_ADD, 3, 4, 5]],
        [[OP_ADD, 0, 1, 3], [OP_DIV, 3, 2, 4]],
    ]
    probe_sets = [([3, 9, 3], [0, 0, 0]), ([10, 20, 5], [0, 0, 0]), ([4, 8, 0], [0, 0, 0])]
    cls_of, n_classes = group_extensional(SOLVER, progs, 3, probe_sets)
    assert n_classes == 1 and cls_of[0] == cls_of[1]


def test_grouping_deterministic():
    res = _search([2, 3, 4, 10], 9)
    a = group_extensional(SOLVER, res.programs, 4, _probes([2, 3, 4, 10]))
    b = group_extensional(SOLVER, res.programs, 4, _probes([2, 3, 4, 10]))
    assert a == b
