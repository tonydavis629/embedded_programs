"""Manufacture sibling groups from GSM8K's written calculator chains.

GSM8K train rows carry their working as ``<<48/2=24>>`` steps. A chain names a computation
over the question's numbers, so it can be turned into a program, and a program can be re-run
on fresh numbers to write siblings: the same wording with every quantity replaced and an
answer computed exactly. Those siblings then go through the ordinary certifier
(:func:`~embedded_programs.gsm8k.data.program_certifier.certify_group`), which recovers
a program from the answers alone.

The chain program is a *construction tool only*. It is never written to disk and never used
as supervision: what the trainer sees is what the answers of the manufactured group certify,
under exactly the contract the AQuA corpus was built under.

Leaf convention (shared with the certifier and the head): slots ``0..k-1`` are the question's
numbers in extractor order, then the constant bank, then one scratch slot per step.
"""
from __future__ import annotations

import random
import re
from fractions import Fraction

import torch

from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_SUB
from embedded_programs.gsm8k.data.fiber_search import leaf_fractions, row_fiber_key
from embedded_programs.gsm8k.data.program_certifier import CohortRow
from embedded_programs.gsm8k.data.numeric_surface import value_to_sci_components
from embedded_programs.gsm8k.reader.constant_bank import constant_me
from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt

Program = list[list[int]]
DEFAULT_BANK = (1, 2, 100)

_DIGITS = re.compile(r"\d[\d,]*(?:\.\d+)?")
_STEP = re.compile(r"(-?\d[\d,]*\.?\d*)\s*([-+*/x×])\s*(-?\d[\d,]*\.?\d*)\s*=\s*(-?\d[\d,]*\.?\d*)")
_OP_CODE = {"+": OP_ADD, "-": OP_SUB, "*": OP_MUL, "x": OP_MUL, "×": OP_MUL, "/": OP_DIV}


def _num(s: str) -> Fraction | None:
    try:
        return Fraction(s.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def _apply(op: int, a: Fraction, b: Fraction) -> Fraction | None:
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_MUL:
        return a * b
    return a / b if b else None


def steps_from(text: str) -> list[tuple[Fraction, str, Fraction, Fraction]]:
    """``(a, op, b, c)`` quadruples in written order, arithmetic already checked."""
    out = []
    for a, op, b, c in _STEP.findall(text):
        fa, fb, fc = _num(a), _num(b), _num(c)
        if fa is None or fb is None or fc is None:
            continue
        got = _apply(_OP_CODE[op], fa, fb)
        if got is not None and got == fc:          # the chain's own arithmetic must hold
            out.append((fa, op, fb, fc))
    return out


def chain_program(leaves: list[Fraction], chain_text: str, answer: Fraction, *,
                  bank=DEFAULT_BANK, max_ops: int = 3) -> Program | str:
    """Written chain -> program over (text leaves + bank), or the reason it cannot be one.

    Binding is by exact value. A text value that repeats binds to its first slot (either slot
    explains the original; the siblings are written from the chosen one and the certifier
    re-derives the program from their answers). A step whose result is already a leaf is
    ``aliased`` and rejected: a later operand could mean either. Everything else the chain
    does not explain (a word number, a fact from outside the question) is ``unresolved`` —
    counted, never patched.
    """
    steps = steps_from(chain_text)
    if not steps:
        return "no_checkable_step"
    if len(steps) > max_ops:
        return "too_deep"
    k = len(leaves)
    fixed: dict[Fraction, int] = {}
    for i, v in enumerate(leaves):
        fixed.setdefault(v, i)
    for j, c in enumerate(bank):
        fixed.setdefault(Fraction(c), k + j)
    scratch: dict[Fraction, int] = {}
    prog: Program = []
    for a, op, b, c in steps:
        ra = fixed.get(a, scratch.get(a))
        rb = fixed.get(b, scratch.get(b))
        if ra is None or rb is None:
            return "unresolved"
        if c in fixed:
            return "aliased"
        tgt = k + len(bank) + len(prog)
        prog.append([_OP_CODE[op], ra, rb, tgt])
        scratch[c] = tgt                            # a repeated value rebinds to the latest step
    if steps[-1][3] != answer:
        return "not_answer"
    return prog


def execute(program: Program, leaves: list[Fraction], *, bank=DEFAULT_BANK) -> list[Fraction] | None:
    """Exact Fraction execution; the step values in order, or None on a bad step."""
    slots = list(leaves) + [Fraction(c) for c in bank]
    out = []
    for op, left, right, tgt in program:
        if not (0 <= left < len(slots) and 0 <= right < len(slots) and tgt == len(slots)):
            return None
        v = _apply(op, slots[left], slots[right])
        if v is None:
            return None
        slots.append(v)
        out.append(v)
    return out


def resample_leaves(question: str, program: Program, leaves: list[Fraction],
                    rng: random.Random, *, bank=DEFAULT_BANK, k: int = 4,
                    tries: int = 300) -> list[tuple[str, Fraction]]:
    """Up to ``k`` siblings: the same words, every number replaced, the answer recomputed.

    A replacement keeps each number's digit length (like ``digit_twin``) so the extractor
    reads the same count in the same order. Accepted only when the program runs cleanly on
    the new numbers — every step a non-negative integer, so a DIV must divide — and the
    answer is not a copy of a leaf or a bank constant, which would let a trivial program
    certify.
    """
    spans = list(_DIGITS.finditer(question))
    if [_num(m.group()) for m in spans] != list(leaves):
        return []
    if any(not v.denominator == 1 or "," in m.group() or "." in m.group()
           for v, m in zip(leaves, spans)):
        return []
    forbidden = {Fraction(c) for c in bank}
    seen = {tuple(m.group() for m in spans)}
    out = []
    for _ in range(tries):
        if len(out) >= k:
            break
        new = []
        for m in spans:
            n = len(m.group())
            new.append(str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1)))
        key = tuple(new)
        if key in seen:
            continue
        seen.add(key)
        vals = [Fraction(s) for s in new]
        if len(set(vals)) != len(vals):
            continue
        run = execute(program, vals, bank=bank)
        if run is None or any(v.denominator != 1 or v < 0 for v in run):
            continue
        answer = run[-1]
        if answer in forbidden or answer in vals:
            continue
        text, last = [], 0
        for m, s in zip(spans, new):
            text.append(question[last:m.start()] + s)
            last = m.end()
        text.append(question[last:])
        out.append(("".join(text), answer))
    return out


@torch.no_grad()
def ordered_leaf_values(question: str, tokenizer, extractor) -> list[Fraction]:
    """A question's quantities as exact values, in the slot order its programs use.

    This is the read :func:`build_certified_programs.read_row` does, kept as values rather
    than as ``(m, e)`` pairs. Programs address slots, a written trace states numbers, so
    this list is what connects the two; getting its order wrong is silent.
    """
    ids = torch.tensor([tokenize_prompt(tokenizer, question)])
    _, mantissas, exponents, found = extractor(ids)
    width = int(found[0])
    return leaf_fractions([int(mantissas[0, i]) for i in range(width)],
                          [int(exponents[0, i]) for i in range(width)])


@torch.no_grad()
def cohort_rows(records: list[dict], tokenizer, extractor, *, bank=DEFAULT_BANK) -> list[CohortRow]:
    """Records -> certifier rows read the way the head reads: extractor leaves, then the bank."""
    bm, be = constant_me(bank)
    bank_m, bank_e = tuple(int(x) for x in bm), tuple(int(x) for x in be)
    rows = []
    for rec in records:
        target = value_to_sci_components(rec.get("answer_value"))
        if target is None:
            continue
        ids = torch.tensor([tokenize_prompt(tokenizer, str(rec["question"]))])
        _, m, e, found = extractor(ids)
        n = int(found[0])
        if not 1 <= n <= extractor.max_operands:
            continue
        ms = tuple(int(m[0, i]) for i in range(n)) + bank_m
        es = tuple(int(e[0, i]) for i in range(n)) + bank_e
        key = row_fiber_key({"input_vals": ms, "input_exponents": es, "num_operands": len(ms),
                             "output_mantissa": int(target[0]), "output_exponent": int(target[1])})
        rows.append(CohortRow(rec | {"_group": rec["group"]}, ms, es, int(target[0]),
                              int(target[1]), n, key))
    return rows


__all__ = ["DEFAULT_BANK", "Program", "chain_program", "cohort_rows", "execute",
           "ordered_leaf_values", "resample_leaves", "steps_from"]
