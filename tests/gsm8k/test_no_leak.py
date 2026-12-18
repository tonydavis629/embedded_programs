"""No-leak guards: gold supervision is train-only and never reaches the executor."""
from __future__ import annotations

import pytest
import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.reader.solver_head import ParallelSolverHead

MAX_OPERANDS = 7
MAX_OPS = 4
N_SLOTS = MAX_OPERANDS + MAX_OPS
H = 32
GROUP_W = 20


def _stub_inputs(B=2, T=12):
    token_hidden = torch.randn(B, T, H)
    step_hidden = torch.randn(B, MAX_OPS, H)
    attn = torch.ones(B, T, dtype=torch.long)
    input_positions = torch.full((B, 16 * GROUP_W), -1, dtype=torch.long)
    input_positions[:, 0] = 0
    input_positions[:, GROUP_W] = 1
    leaf_m = torch.zeros(B, N_SLOTS, dtype=torch.long)
    leaf_e = torch.zeros(B, N_SLOTS, dtype=torch.long)
    leaf_m[:, 0], leaf_m[:, 1] = 6, 2
    num_operands = torch.tensor([2, 2])
    return token_hidden, step_hidden, attn, input_positions, leaf_m, leaf_e, num_operands


def test_eval_forward_refuses_gold_injection() -> None:
    head = ParallelSolverHead(H, d_op=256, max_operands=MAX_OPERANDS, max_ops=MAX_OPS, top_k=4, attn_dim=32)
    head.eval()
    th, sh, attn, ip, lm, le, n = _stub_inputs()
    # eval forward without gold works...
    out = head(th, attn, lm, le, n, input_positions=ip, step_hidden=sh)
    assert out["result"].answer_m.shape[0] == 2
    # ...but passing gold at eval is unreachable (hard-guarded).
    with pytest.raises(AssertionError):
        head(th, attn, lm, le, n, input_positions=ip, step_hidden=sh,
             gold_m=torch.tensor([8, 8]), gold_e=torch.tensor([0, 0]))


def test_eval_prediction_does_not_depend_on_any_gold_value() -> None:
    """The eval argmax is a pure function of the hidden states / leaves — no gold."""
    solver = ArithmeticSolver(N_SLOTS, MAX_OPS, top_k=4)
    solver.eval()
    B = 3
    leaf_m = torch.randint(1, 9, (B, N_SLOTS))
    leaf_e = torch.zeros(B, N_SLOTS, dtype=torch.long)
    num_operands = torch.tensor([2, 2, 2])
    p_op = torch.softmax(torch.randn(B, MAX_OPS, 6), -1)
    p_left = torch.softmax(torch.randn(B, MAX_OPS, N_SLOTS), -1)
    p_right = torch.softmax(torch.randn(B, MAX_OPS, N_SLOTS), -1)
    p_tgt = torch.softmax(torch.randn(B, MAX_OPS, N_SLOTS), -1)
    out1 = solver(leaf_m, leaf_e, num_operands, p_op, p_left, p_right, p_tgt)
    out2 = solver(leaf_m, leaf_e, num_operands, p_op, p_left, p_right, p_tgt)
    # determinism + no gold path: identical predictions across calls.
    assert torch.equal(out1.answer_m, out2.answer_m)
    assert torch.equal(out1.answer_e, out2.answer_e)
    assert out1.gold_logprob is None
