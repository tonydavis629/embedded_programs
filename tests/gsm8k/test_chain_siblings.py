"""Behavior of chain-manufactured sibling groups.

A written calculator chain must become a program that the compiled executor runs to the
labelled answer; that program must produce siblings the compiled extractor reads in the same
slot order; and the rows the certifier emits from those siblings must have the schema the
AQuA corpus has, so one trainer reads both.
"""
from __future__ import annotations

import json
import pathlib
import random
from fractions import Fraction

import pytest
import torch

from embedded_programs.gsm8k.program.arith_kernels import canonicalize
from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.compilers._ops import OP_NOP
from embedded_programs.config.constants import DATA_EXT_ROOT
from embedded_programs.gsm8k.data.group_fiber_search import GroupSearchLimits
from embedded_programs.gsm8k.data.program_certifier import (
    CertificationLimits,
    ProposalBank,
    certify_group,
)
from embedded_programs.gsm8k.data.chain_siblings import (
    chain_program,
    cohort_rows,
    execute,
    ordered_leaf_values,
    resample_leaves,
)
from embedded_programs.gsm8k.reader.constant_bank import constant_me

MODEL = pathlib.Path("models/qwen35_4b")
AQUA = pathlib.Path(f"{DATA_EXT_ROOT}/aqua_certified_programs.jsonl")
BANK = (1, 2, 100)
NATALIA = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many "
           "clips in May. How many clips did Natalia sell altogether in April and May?")
CHAIN = "48/2=24 48+24=72"


def _program():
    prog = chain_program([Fraction(48)], CHAIN, Fraction(72), bank=BANK)
    assert isinstance(prog, list) and len(prog) == 2
    return prog


def test_natalia_chain_runs_to_72_on_the_compiled_solver():
    prog = _program()
    solver = ArithmeticSolver.from_operands(11, 3)
    bm, be = constant_me(BANK)
    m = torch.zeros(1, 11, dtype=torch.long)
    e = torch.zeros(1, 11, dtype=torch.long)
    m[0, 0], m[0, 1:4] = 48, bm
    e[0, 1:4] = be
    expr = torch.full((1, 3, 4), OP_NOP, dtype=torch.long)
    expr[0, :2] = torch.tensor(prog)
    om, oe, status = solver.solve_program(m, e, expr, torch.tensor([4]))
    gm, ge = canonicalize(torch.tensor([72]), torch.tensor([0]))
    cm, ce = canonicalize(om, oe)
    assert int(status[0]) == 0 and (int(cm[0]), int(ce[0])) == (int(gm[0]), int(ge[0]))


@pytest.mark.parametrize("leaves,chain,answer,reason", [
    ([5], "5+3=8", 8, "unresolved"),
    ([4], "4/2=2", 2, "aliased"),
    ([4], "4+1=5", 9, "not_answer"),
    ([7], "7+1=8 8+1=9 9+1=10 10+1=11", 11, "too_deep"),
    ([7], "no arithmetic here", 7, "no_checkable_step"),
])
def test_rejections_name_their_reason(leaves, chain, answer, reason):
    out = chain_program([Fraction(v) for v in leaves], chain, Fraction(answer), bank=BANK)
    assert out == reason


def test_repeated_text_value_binds_to_its_first_slot():
    prog = chain_program([Fraction(3), Fraction(3), Fraction(5)], "3+5=8", Fraction(8), bank=BANK)
    assert prog == [[0, 0, 2, 6]]


def test_div_chain_resamples_to_siblings_with_integral_steps():
    prog = _program()
    sibs = resample_leaves(NATALIA, prog, [Fraction(48)], random.Random(0), bank=BANK, k=4)
    assert len(sibs) >= 3
    for q, ans in sibs:
        assert q != NATALIA
        n = Fraction(q.split(" ")[4])                  # "...clips to <n> of her..."
        run = execute(prog, [n], bank=BANK)
        assert n % 2 == 0 and all(v.denominator == 1 for v in run) and run[-1] == ans


@pytest.fixture(scope="module")
def tokenizer():
    if not MODEL.exists():
        pytest.skip("model not available")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def test_extractor_reads_resampled_values_in_slot_order(tokenizer):
    prog = _program()
    ex = ArithNumberExtractor(tokenizer, max_operands=8, n_slots=11)
    for q, _ in resample_leaves(NATALIA, prog, [Fraction(48)], random.Random(1), bank=BANK, k=3):
        assert ordered_leaf_values(q, tokenizer, ex) == [Fraction(q.split(" ")[4])]


def test_certified_rows_have_the_aqua_schema(tokenizer):
    if not AQUA.exists():
        pytest.skip("AQuA certified corpus not available")
    prog = _program()
    sibs = resample_leaves(NATALIA, prog, [Fraction(48)], random.Random(2), bank=BANK, k=4)
    recs = [{"question": NATALIA, "answer_value": 72.0, "group": "gsm8k_chain:0", "options": []}]
    recs += [{"question": q, "answer_value": float(a), "group": "gsm8k_chain:0", "options": []}
             for q, a in sibs]
    ex = ArithNumberExtractor(tokenizer, max_operands=8, n_slots=11)
    rows = cohort_rows(recs, tokenizer, ex, bank=BANK)
    limits = CertificationLimits(
        min_siblings=3, max_programs=256, cohort_deadline_s=60, max_search_siblings=6,
        # the same two depth-3 tiers the corpus builder uses: leaves consumed once, then reused
        search_tiers=(GroupSearchLimits(3, 500_000, 512, 256, False, 4096, 60),
                      GroupSearchLimits(3, 500_000, 512, 256, True, 4096, 60)))
    result = certify_group(rows, ArithmeticSolver.from_operands(11, 3), ProposalBank({}, {}), limits)
    assert len(result.rows) == len(recs)
    with AQUA.open() as f:
        aqua_keys = set(json.loads(f.readline()))
    assert set(result.rows[0]) - {"fiber_key"} == aqua_keys      # the builder drops the key
    assert not result.rows[0]["options"]
    assert any(execute(p, [Fraction(48)], bank=BANK) and
               execute(p, [Fraction(48)], bank=BANK)[-1] == 72 for p in result.rows[0]["programs"])
