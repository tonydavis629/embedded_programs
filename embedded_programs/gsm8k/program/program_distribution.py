"""Exact pushforward of an explicit distribution over complete arithmetic programs.

The class index is shared by every instruction and register read. Integer execution
uses the canonical compiled kernels; gradients flow through program log probabilities.
This is linear in inventory size, not a compact representation of all programs.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import (
    ArithmeticSolveResult, ArithmeticSolver, STATUS_OK, canonicalize,
)
from embedded_programs.core.answer_distribution import merge_answer_pairs
from embedded_programs.compilers._ops import OP_NOP


@dataclass
class ProgramExecution:
    """The answer law plus per-program outcomes for stable answer-only likelihood."""

    logp: torch.Tensor
    m: torch.Tensor
    e: torch.Tensor
    status: torch.Tensor
    outside_p: torch.Tensor | None = None  # mass mapped to failure outside the executable syntax

    @cached_property
    def result(self):
        """Merge answers on demand; answer-NLL training needs only per-program outcomes."""
        p = self.logp.exp()
        ok = self.status == STATUS_OK
        am, ae, ap = merge_answer_pairs(self.m, self.e, p * ok)
        index = ap.argmax(-1, keepdim=True)
        return ArithmeticSolveResult(
            am.gather(1, index).squeeze(1), ae.gather(1, index).squeeze(1), am, ae, ap,
            failure_p=(p * ~ok).sum(-1) + (0. if self.outside_p is None else self.outside_p))

    def answer_matches(self, gold_m, gold_e):
        """Training supervision only: identify programs executing to a supplied answer."""
        gm, ge = canonicalize(gold_m, gold_e)
        return ((self.m == gm[:, None]) & (self.e == ge[:, None])
                & (self.status == STATUS_OK))

    def log_prob(self, gold_m, gold_e):
        """Training loss only: sum all successful programs reaching the supplied answer.

        An absent answer has a fixed loss floor and no invented gradient/support.
        Failure remains an outcome; valid answers are never renormalized to sum to one.
        """
        match = self.answer_matches(gold_m, gold_e)
        has = match.any(-1)
        masked = self.logp.masked_fill(~match, -torch.inf)
        # Avoid the undefined backward of logsumexp([-inf, ...]) on absent answers.
        safe = torch.where(has[:, None], masked, torch.zeros_like(masked))
        return torch.where(has, safe.logsumexp(-1), safe.new_full(has.shape, math.log(1e-12)))


def pool_importance_executions(blocks, log_partitions, sample_counts):
    """Pool independent ratio estimates using their unnormalized sample sums.

    A block contributes n*Z_hat times its normalized outcome law. Averaging the
    normalized laws equally generally gives a different estimator. Pooling does
    not remove finite-sample ratio bias or provide a convergence certificate.
    """
    counts = torch.as_tensor(sample_counts, device=log_partitions.device, dtype=log_partitions.dtype)
    raw = log_partitions + counts.log()
    available = raw.isfinite().any(-1)
    offsets = torch.where(available[:, None], raw, torch.zeros_like(raw)).log_softmax(-1)
    logp = torch.cat([block.logp + offsets[:, i, None] for i, block in enumerate(blocks)], -1)
    m, e, status = [torch.cat([getattr(block, key) for block in blocks], -1) for key in ('m', 'e', 'status')]
    fallback = torch.full_like(logp, -torch.inf)
    fallback[:, 0] = 0.
    logp = torch.where(available[:, None], logp, fallback)
    status = torch.where(available[:, None], status, torch.ones_like(status))
    outside = None
    if any(block.outside_p is not None for block in blocks):
        masses = torch.stack([block.outside_p if block.outside_p is not None else raw.new_zeros(len(raw))
                              for block in blocks], -1)
        outside = (masses * offsets.exp()).sum(-1) * available
    return ProgramExecution(logp, m, e, status, outside)


@dataclass
class ProgramDistribution:
    """Program probabilities and hard instructions, with optional outside-syntax mass."""

    logp: torch.Tensor
    programs: torch.Tensor
    outside_p: torch.Tensor | None = None

    def execute(self, solver: ArithmeticSolver, leaf_m, leaf_e, num_operands,
                *, chunk_size: int = 8192) -> ProgramExecution:
        """Execute every inventory member in tensor batches, without answer input/pruning."""
        B, C = self.logp.shape
        ms, es, statuses = [], [], []
        for start in range(0, C, chunk_size):
            programs = self.programs[:, start:start + chunk_size]
            width = programs.shape[1]
            m, e, status = solver.solve_program(
                leaf_m.repeat_interleave(width, 0), leaf_e.repeat_interleave(width, 0),
                programs.reshape(B * width, solver.max_ops, 4),
                num_operands.repeat_interleave(width, 0))
            m, e = canonicalize(m, e)
            ms.append(m.view(B, width))
            es.append(e.view(B, width))
            statuses.append(status.view(B, width))
        m, e, status = torch.cat(ms, 1), torch.cat(es, 1), torch.cat(statuses, 1)
        return ProgramExecution(self.logp, m, e, status, self.outside_p)


class ProgramInventory(torch.nn.Module):
    """Compile construction-time operator/reference lists to tensor instructions.

    Nonnegative references name input leaves; -(k+1) names scratch write k.
    Binding to each question's leaf count uses tensors only and preserves invalid
    leaf references as failures rather than aliasing scratch registers.
    """
    def __init__(self, inventory, *, max_ops):
        super().__init__()
        if not inventory or any(len(program) > max_ops for program in inventory):
            raise ValueError('inventory must be nonempty and fit max_ops')
        C = len(inventory)
        op = torch.full((C, max_ops), OP_NOP, dtype=torch.long)
        left = torch.zeros(C, max_ops, dtype=torch.long)
        right = torch.zeros(C, max_ops, dtype=torch.long)
        present = torch.zeros(C, max_ops, dtype=torch.bool)
        for c, prog in enumerate(inventory):
            for t, (o, l, r) in enumerate(prog):
                if o not in (0, 1, 2, 3) or any(x < 0 and -x - 1 >= t for x in (l, r)):
                    raise ValueError("inventory requires arithmetic ops and causal scratch reads")
                op[c, t], left[c, t], right[c, t], present[c, t] = o, l, r, True
        self.register_buffer("op", op)
        self.register_buffer("left", left)
        self.register_buffer("right", right)
        self.register_buffer("present", present)
        leaf_ref = torch.where(present & (left >= 0), left, -1).amax(-1)
        leaf_ref = torch.maximum(leaf_ref, torch.where(present & (right >= 0), right, -1).amax(-1))
        self.register_buffer("max_leaf", leaf_ref, persistent=False)
        self.max_ops = max_ops

    def _resolve(self, ref: torch.Tensor, nop: torch.Tensor) -> torch.Tensor:
        """[C,T] refs -> [B,C,T] slot indices (scratch refs shift by the row's leaf count)."""
        ref = ref.unsqueeze(0)
        nop = nop.view(-1, 1, 1)
        # An unavailable leaf must not alias a scratch slot with the same integer index.
        leaf = torch.where(ref < nop, ref, torch.full_like(ref, -1))
        return torch.where(ref < 0, nop + (-ref - 1), leaf)

    def forward(self, num_operands):
        batch, width = len(num_operands), len(self.op)
        shape = (batch, width, self.max_ops)
        op = torch.where(self.present, self.op, torch.full_like(self.op, OP_NOP))
        target = (num_operands[:, None, None] + torch.arange(self.max_ops, device=self.op.device)).expand(shape)
        return torch.stack([op[None].expand(shape), self._resolve(self.left, num_operands),
                            self._resolve(self.right, num_operands), target], -1)
