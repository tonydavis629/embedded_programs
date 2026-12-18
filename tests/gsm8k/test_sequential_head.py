"""Behavioural invariants of the latent-step parser head.

Not internal-contract tests: we assert the structural property the head provides —
causal operand reads (a step can only read leaves and scratch registers written by
earlier steps) — over the LLM-supplied per-step reps.
"""
from __future__ import annotations

import torch

from embedded_programs.gsm8k.reader.adapters import ParallelAdapters

MO, MOPS, H, D = 7, 6, 32, 16


def _head():
    torch.manual_seed(0)
    return ParallelAdapters(H, 64, max_operands=MO, max_ops=MOPS, attn_dim=D)


def test_reads_are_causal():
    """At step t the left/right pointers put no mass on a slot that is neither a leaf
    nor a scratch register written by an earlier step (slot >= num_operands + t)."""
    head = _head().eval()
    B, T = 4, 12
    th = torch.randn(B, T, H)
    attn = torch.ones(B, T, dtype=torch.long)
    leaf_reps = torch.randn(B, MO, H)
    step_hidden = torch.randn(B, MOPS, H)
    num_operands = torch.tensor([2, 3, 4, 2])
    with torch.no_grad():
        _p_op, p_left, p_right, _p_tgt = head(th, attn, leaf_reps, num_operands, step_hidden)
    n_slots = MO + MOPS
    slot = torch.arange(n_slots)
    for b in range(B):
        nop = int(num_operands[b])
        for t in range(MOPS):
            allowed = slot < (nop + t)            # leaves + scratch written before t
            for p in (p_left[b, t], p_right[b, t]):
                assert float(p[~allowed].sum()) < 1e-6, (b, t)
            if t == 0:                            # step 0 reads only leaves
                assert float(p_left[b, 0, nop:].sum()) < 1e-6


def test_earlier_scratch_becomes_readable():
    """A scratch register is masked at the step that writes it and readable at the
    next step (so a later op can consume an earlier intermediate)."""
    head = _head().eval()
    B, T = 1, 10
    th = torch.randn(B, T, H)
    attn = torch.ones(B, T, dtype=torch.long)
    leaf_reps = torch.randn(B, MO, H)
    step_hidden = torch.randn(B, MOPS, H)
    num_operands = torch.tensor([2])
    with torch.no_grad():
        _p_op, p_left, _p_right, _p_tgt = head(th, attn, leaf_reps, num_operands, step_hidden)
    nop = int(num_operands[0])
    assert float(p_left[0, 0, nop]) < 1e-6              # scratch0 unwritten at step 0
    assert float(p_left[0, 1, : nop + 1].sum()) > 0.99  # readable at step 1 (leaves+scratch0)
