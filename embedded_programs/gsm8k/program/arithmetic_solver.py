"""The one arithmetic executor: a soft slot-DAG over sparse top-K ``(m, e)`` hypotheses.

:meth:`ArithmeticSolver.forward` is the differentiable executor. Per step it consumes
distributions ``P_op / P_left / P_right / P_tgt`` from the LLM parser head and propagates
a sparse top-K set of exact ``(m, e)`` hypotheses per slot. Gates and conditional
normalizations propagate probabilities and surviving execution mass. Gradients flow
through these **probabilities** and the ``P_*`` logits, never the integer ``(m, e)``.

This is a marginal-register approximation, not generally the pushforward of a
distribution over committed programs. Repeated reads of the same uncertain slot
are multiplied as independent draws; even with zero pruning this can introduce
impossible outcomes. Exact explicit program laws use ``ProgramDistribution``.
Invalid reads/writes, undefined arithmetic and omitted top-K mass are retained as
failure rather than silently becoming a numeric answer or a no-op. Conditional
register values are still a marginal approximation even when pruning is absent.

:meth:`ArithmeticSolver.solve_program` is the exact corner: a bounded RPN program
``(op, left, right, target)`` evaluated in one vectorized pass with full ``status`` bits.
Feeding one-hot ``P_*`` to :meth:`forward` reproduces its value (asserted in the solver
tests): one-hot inputs collapse each MLE primitive to its vertex, so the two paths agree
exactly. Both share the same ``(m, e)`` arithmetic (:func:`~.arith_kernels.apply_binop`).

Top-K pruning is a hard boundary; **train-only** gold-support injection rank-boosts the
gold ``(m, e)`` so it survives the prune while keeping its *real* model-produced
probability as its mass. This shapes the support set, not the logits, and is
hard-guarded (``assert self.training``) so it is unreachable at eval.

No learned parameters. The compiler supplies derived operation/register/scaling
buffers; they are serialized in compiler artifacts, not in adapter checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.gsm8k.program.arith_kernels import (
    apply_binop,
    canonicalize,
    gold_mass_logprob,
)
from embedded_programs.core.soft_logic import p_and, p_not, p_where
from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_NOP, OP_SUB

_GOLD_RANK_BOOST = 1e18  # selection-only; never added to a hypothesis's mass

# Exact-evaluator (solve_program) status bits.
STATUS_OK = 0
STATUS_INVALID_PROGRAM = 1 << 0
STATUS_EXPONENT_OVERFLOW = 1 << 1
STATUS_DIVIDE_BY_ZERO = 1 << 2
_EXP_OVERFLOW_LIMIT = 10**9


def _collide(m: torch.Tensor, e: torch.Tensor, p: torch.Tensor):
    """Sum probability mass over identical ``(m, e)`` hypotheses (mass-preserving).

    Operates on the last dim with arbitrary leading (batch/slot) dims. ``(m, e)``
    are compared directly (no packed key) so unbounded un-normalized mantissas — a
    mul can reach ~9e18 — never risk int64 overflow. Each kept representative
    carries its group's total mass; duplicates are zeroed.

    Comparison is by stored representation, not by value. Value-level merging remains a
    readout concern; the division branch of :func:`apply_binop` canonicalizes its operands,
    so fixed-scale division intermediates can be divided again by value.
    """
    eq = (m.unsqueeze(-1) == m.unsqueeze(-2)) & (e.unsqueeze(-1) == e.unsqueeze(-2))
    group_p = (eq.to(p.dtype) * p.unsqueeze(-2)).sum(-1)     # [..., N] group total
    n = m.shape[-1]
    idx = torch.arange(n, device=m.device)
    earlier = (idx.unsqueeze(-1) > idx.unsqueeze(-2))        # [N, N]: i later than j
    has_earlier_dup = (eq & earlier).any(-1)                 # [..., N]
    new_p = torch.where(has_earlier_dup, torch.zeros_like(group_p), group_p)
    return m, e, new_p


def _topk(m, e, p, k, gold_m=None, gold_e=None):
    """Collide then keep the ``k`` highest-mass hypotheses along the last dim.

    ``gold_m / gold_e`` (training only) force the gold key into the kept set by
    rank — its retained mass is the *real* collided probability, not a boost.

    The gold *test* is by value, the state is not. A division result lives in fixed-scale
    form ``(q * 10^9, e - 9)``, which never equals canonical gold, so gold protection
    silently never fired for division: its low-mass hypotheses were pruned before any
    gradient could reach the div op (measured: div-with-distractors trains at 0.00, div
    alone at 1.00). Canonicalizing for the comparison fixes that. Stored hypotheses remain
    unnormalized so support bookkeeping is stable; the shared division kernel canonicalizes
    operands when it consumes them, preserving hard/soft agreement and nested arithmetic.
    """
    m, e, p = _collide(m, e, p)
    rank = p
    if gold_m is not None:
        # Only the collided representative carries mass (duplicates are zeroed);
        # boost it alone, else a tie at the rank ceiling lets topk pick a 0-mass dup.
        cm, ce = canonicalize(m, e)              # value-level gold test only, never stored
        is_gold = (cm == gold_m.unsqueeze(-1)) & (ce == gold_e.unsqueeze(-1)) & (p > 0)
        rank = torch.where(is_gold, p + _GOLD_RANK_BOOST, p)
    k = min(int(k), p.shape[-1])
    top = torch.topk(rank, k, dim=-1).indices
    return torch.gather(m, -1, top), torch.gather(e, -1, top), torch.gather(p, -1, top)


@dataclass
class ArithmeticSolveResult:
    """Argmax answer + the (collided) answer distribution and optional gold logprob."""

    answer_m: torch.Tensor          # [B] long
    answer_e: torch.Tensor          # [B] long
    ans_m: torch.Tensor             # [B, N] long hypotheses
    ans_e: torch.Tensor             # [B, N] long
    ans_p: torch.Tensor             # [B, N] float mass (unnormalized)
    gold_logprob: torch.Tensor | None = None  # [B] log P(gold | answer dist)
    failure_p: torch.Tensor | None = None     # [B] invalid/outside retained execution mass

    @property
    def answer_valid(self):
        """Whether the numeric readout has any successful execution mass."""
        return self.ans_p.sum(-1) > 0

    @property
    def confidence(self):
        """Top-answer probability, retaining explicit execution failures in the denominator."""
        total = self.ans_p.sum(-1)
        if self.failure_p is not None:
            total = total + self.failure_p
        return self.ans_p.max(-1).values / total.clamp_min(1e-30)


class ArithmeticSolver(nn.Module):
    """Soft slot-DAG executor over sparse top-K ``(m, e)`` hypotheses, plus
    :meth:`solve_program` (the exact one-hot corner)."""

    def __init__(
        self,
        n_slots: int,
        max_ops: int,
        *,
        top_k: int = 8,
        k_in: int | None = None,
        n_ops: int = 6,
    ) -> None:
        super().__init__()
        from embedded_programs.compilers.arithmetic_program import compile_arithmetic
        from embedded_programs.compilers.solver_schemas import gsm8k_schema

        schema = gsm8k_schema(n_slots=n_slots, max_ops=max_ops, top_k=top_k, k_in=k_in, n_ops=n_ops)
        self._install(schema, compile_arithmetic(schema))

    def _install(self, schema, tensors):
        self.n_slots = int(schema['n_slots'])
        self.max_ops = int(schema['max_ops'])
        self.top_k = int(schema['top_k'])
        self.k_in = int(schema['k_in'])
        self.n_ops = len(schema['operations'])
        for name, value in tensors.items():
            self.register_buffer(name, value.detach().clone(), persistent=False)

    @classmethod
    def from_compiled(cls, schema, tensors):
        """Install emitted constants without rerunning a compiler or fitting parameters."""
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model._install(schema, tensors)
        return model

    @classmethod
    def from_operands(cls, max_operands: int, max_ops: int, **kw) -> "ArithmeticSolver":
        """Size by the exact evaluator's ``(max_operands, max_ops)`` convention
        (``n_slots = max_operands + max_ops``); :meth:`forward` and :meth:`solve_program`
        share it."""
        return cls(int(max_operands) + int(max_ops), int(max_ops), **kw)

    # ---- one step -----------------------------------------------------------

    def write_value(self, val_m, val_e, val_p, p_op, p_left, p_right,
                    gold_m=None, gold_e=None, trace=None, honest_out=False):
        """The value this step *computes*, before it is written anywhere.

        Reads the two operand mixtures, runs the 4 x k_in x k_in op cross-product, and
        prunes to the top-K written-value distribution ``(wv_m, wv_e, wv_p)`` plus its
        total ``write_mass[B]``. Split out of :meth:`_step` so a caller that materializes
        intermediates (the recurrent head) can render this distribution as tokens between
        computing it and committing it to a slot.

        ``honest_out`` additionally returns the same distribution pruned **without**
        gold-support injection. A caller that shows this value to the LLM must render the
        honest one: the injected set can contain the gold answer's ``(m, e)`` purely
        because it is gold, and a train-time-only difference in what the model reads is
        both a leak and a train/eval mismatch.
        """
        B, S, K = val_m.shape
        Kin = self.k_in

        # 1) soft operand mixtures: AND the read pointer with each slot's hypothesis mass
        #    (joint P(read this slot AND this hypothesis present)); _topk/_collide do the
        #    value-aware select-sum over the (m,e) codomain.
        left_mass = p_and(p_left.unsqueeze(-1), val_p).reshape(B, S * K)
        right_mass = p_and(p_right.unsqueeze(-1), val_p).reshape(B, S * K)
        lm, le, lp = _topk(
            val_m.reshape(B, S * K), val_e.reshape(B, S * K), left_mass, Kin)
        rm, re, rp = _topk(
            val_m.reshape(B, S * K), val_e.reshape(B, S * K), right_mass, Kin)

        # 2) 4 x Kin x Kin op cross-product through the shared (m,e) kernel.
        op_codes = self.op_codes.to(val_m.device).view(1, 4, 1, 1)
        opc = op_codes.expand(B, 4, Kin, Kin)
        Lm = lm.view(B, 1, Kin, 1).expand(B, 4, Kin, Kin)
        Le = le.view(B, 1, Kin, 1).expand(B, 4, Kin, Kin)
        Rm = rm.view(B, 1, 1, Kin).expand(B, 4, Kin, Kin)
        Re = re.view(B, 1, 1, Kin).expand(B, 4, Kin, Kin)
        # Stored un-normalized, exactly like the hard solver. The division branch
        # canonicalizes inputs when needed for representation-invariant nested division.
        cm, ce, divzero = apply_binop(opc, Lm, Le, Rm, Re, powers=self.powers_of_ten)
        # op-choice AND left-hypothesis AND right-hypothesis -> written-value mass [B,4,Kin,Kin].
        cp = p_and(p_and(p_op[:, :4].view(B, 4, 1, 1), lp.view(B, 1, Kin, 1)),
                   rp.view(B, 1, 1, Kin))
        cp = cp * ~divzero

        # 3) collide + prune to the written-value distribution (gold-injected).
        flat = (cm.reshape(B, -1), ce.reshape(B, -1), cp.reshape(B, -1))
        wv_m, wv_e, wv_p = _topk(*flat, K, gold_m, gold_e)
        write_mass = wv_p.sum(-1)                                # [B]
        arithmetic_mass = p_op[:, :4].sum(-1)
        if honest_out:
            honest = (wv_m, wv_e, wv_p) if gold_m is None else _topk(*flat, K)
            return wv_m, wv_e, wv_p, write_mass, arithmetic_mass, honest
        if trace is not None:
            trace.append({
                "drop_left": (left_mass.sum(-1) - lp.sum(-1)).detach(),
                "drop_right": (right_mass.sum(-1) - rp.sum(-1)).detach(),
                "drop_write": (cp.reshape(B, -1).sum(-1) - write_mass).detach(),
                "write_mass": write_mass.detach(),
            })
        return wv_m, wv_e, wv_p, write_mass, arithmetic_mass

    def commit(self, val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands,
               wv_m, wv_e, wv_p, write_mass, arithmetic_mass, p_tgt,
               gold_m=None, gold_e=None, trace=None):
        """Write ``(wv_m, wv_e, wv_p)`` into the slots under the write pointer and advance
        the soft answer pointer. The second half of a step; see :meth:`write_value`."""
        B, S, K = val_m.shape

        # The hard language writes only fresh scratch registers. Keep the same
        # validity boundary here; the occupancy and value laws remain marginal
        # approximations, but their one-hot corner agrees on successes and failures.
        slots = self.slot_ids.to(val_m.device).view(1, S)
        scratch = (slots >= num_operands[:, None]) & (slots < num_operands[:, None] + self.max_ops)
        target = p_tgt * scratch * (1 - written_p)
        target_mass = target.sum(-1)
        valid_write = write_mass * target_mass
        survives = (1 - arithmetic_mass + valid_write).clamp(0, 1)
        tiny = torch.finfo(val_p.dtype).tiny
        p_tgt = target / target_mass[:, None].clamp_min(tiny)
        wv_p = wv_p * (target_mass / survives.clamp_min(tiny))[:, None]
        write_mass = valid_write / survives.clamp_min(tiny)
        alive_p = alive_p * survives

        # 4) soft overwrite of every slot, weighted by the write pointer. Per slot the gate
        #    g = P(written this step) = p_tgt AND write_mass; old mass keeps p_not(g), the new
        #    value enters with mass p_tgt AND wv_p (concatenated, then collided/pruned).
        g = p_and(p_tgt, write_mass.unsqueeze(-1))              # [B,S]
        old_p = p_and(val_p, p_not(g).unsqueeze(-1))
        new_m = wv_m.unsqueeze(1).expand(B, S, K)
        new_e = wv_e.unsqueeze(1).expand(B, S, K)
        new_p = p_and(wv_p.unsqueeze(1), p_tgt.unsqueeze(-1))   # [B,S,K]
        cat_m = torch.cat([val_m, new_m], dim=-1)
        cat_e = torch.cat([val_e, new_e], dim=-1)
        cat_p = torch.cat([old_p, new_p], dim=-1)
        g_m = gold_m.unsqueeze(-1).expand(B, S) if gold_m is not None else None
        g_e = gold_e.unsqueeze(-1).expand(B, S) if gold_e is not None else None
        val_m, val_e, val_p = _topk(cat_m, cat_e, cat_p, K, g_m, g_e)

        # 5) advance the soft answer pointer to this step's write target (soft gate on write_mass).
        answer_slot = p_where(write_mass.unsqueeze(-1), p_tgt, answer_slot)
        written_p = written_p + (1 - written_p) * g
        if trace is not None:
            # Per-prune-site discarded mass [B]. This measures truncation only: it
            # does not bound errors from multiplying dependent register marginals.
            trace[-1]["drop_overwrite"] = (
                cat_p.sum(-1).sum(-1) - val_p.sum(-1).sum(-1)).detach()
        return val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands

    def _step(self, val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands,
              p_op, p_left, p_right, p_tgt,
              gold_m, gold_e, trace=None):
        """One full step: compute the written value, then commit it."""
        wv = self.write_value(val_m, val_e, val_p, p_op, p_left, p_right, gold_m, gold_e, trace)
        return self.commit(val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands,
                           *wv, p_tgt, gold_m, gold_e, trace)

    # ---- full program -------------------------------------------------------

    def forward(self, leaf_m, leaf_e, num_operands, p_op, p_left, p_right, p_tgt,
                gold_m=None, gold_e=None, trace=None) -> ArithmeticSolveResult:
        """Run ``max_ops`` soft steps and read the answer at the last written slot.

        ``leaf_m / leaf_e`` ``[B, S]`` are the typed operand ``(m, e)`` in text order
        (slots ``>= num_operands`` are empty scratch). ``p_op`` ``[B, T, n_ops]``,
        ``p_left/right/tgt`` ``[B, T, S]``. ``gold_*`` (``[B]``) enable train-only
        gold-support injection and the gold logprob. Pass a list as ``trace`` to collect
        per-step discarded-mass diagnostics from every prune site (eval-side only).
        """
        if gold_m is not None:
            assert self.training, "gold-support injection must never run at eval"
        state = self.init_state(leaf_m, leaf_e, num_operands, dtype=p_op.dtype)
        for t in range(p_op.shape[1]):
            state = self._step(*state, p_op[:, t], p_left[:, t], p_right[:, t], p_tgt[:, t],
                               gold_m, gold_e, trace)
        return self.readout(*state, gold_m, gold_e)

    # ---- interleaved-execution surface (value-grounded reading reuses this math) ----

    def init_state(self, leaf_m, leaf_e, num_operands, *, dtype=torch.float32, virtual=None,
                   typed=None):
        """Initial value/answer laws, surviving mass, write occupancy and leaf count.

        Leaves start in slot-0 hypotheses,
        the answer pointer on the last leaf (the exact evaluator's 0-op readout).

        ``virtual = (m, e, p)`` shaped ``[B, V, K']`` adds operands the text never wrote as
        digits (word numbers, percent's 100, unit constants) in the **last** ``V`` slots, so
        typed-leaf and scratch indexing is untouched. Unlike a typed leaf these carry a
        *distribution* over candidate values — the reader is unsure what "a few" or "a
        quarter" is worth — which the executor already supports per slot.
        """
        B, S = leaf_m.shape
        K = self.top_k
        device = leaf_m.device
        leaf_mask = self.slot_ids.to(device).unsqueeze(0) < num_operands.unsqueeze(1)  # [B,S]
        val_m = torch.zeros(B, S, K, dtype=torch.long, device=device)
        val_e = torch.zeros(B, S, K, dtype=torch.long, device=device)
        val_p = torch.zeros(B, S, K, dtype=dtype, device=device)
        if typed is None:
            val_m[:, :, 0] = torch.where(leaf_mask, leaf_m, torch.zeros_like(leaf_m))
            val_e[:, :, 0] = torch.where(leaf_mask, leaf_e, torch.zeros_like(leaf_e))
            val_p[:, :, 0] = leaf_mask.to(dtype)
        else:
            # ``typed = (m, e, p)`` [B, G, Kt]: a learned reader is unsure what each typed
            # leaf is worth, so leaves start as value distributions like virtual slots do.
            t_m, t_e, t_p = typed
            G, Kt = t_m.shape[1], min(t_m.shape[2], K)
            val_m[:, :G, :Kt] = t_m[:, :, :Kt]
            val_e[:, :G, :Kt] = t_e[:, :, :Kt]
            val_p[:, :G, :Kt] = t_p[:, :, :Kt].to(dtype) * leaf_mask[:, :G].unsqueeze(-1).to(dtype)
        if virtual is not None:
            v_m, v_e, v_p = virtual
            V, Kv = v_m.shape[1], min(v_m.shape[2], K)
            val_m[:, S - V:, :Kv] = v_m[:, :, :Kv]
            val_e[:, S - V:, :Kv] = v_e[:, :, :Kv]
            val_p[:, S - V:, :Kv] = v_p[:, :, :Kv].to(dtype)
        last_leaf = (num_operands - 1).clamp(min=0, max=S - 1)
        answer_slot = torch.zeros(B, S, dtype=dtype, device=device)
        answer_slot.scatter_(1, last_leaf.unsqueeze(1), 1.0)
        alive_p = (num_operands > 0).to(dtype)
        written_p = torch.zeros(B, S, dtype=dtype, device=device)
        return val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands

    def value_features(self, val_m, val_e, val_p):
        """Differentiable per-slot value descriptor ``[B, S, 2]`` = (soft expected signed
        log10 magnitude, total mass). The read grounding: this is what a scratch slot's
        key can carry so a read pointer has an actual (answer-correlated) value to bind
        against — not just the LLM's content-free latent for the writing step.
        Differentiable in ``val_p``."""
        mag = torch.log10(val_m.abs().clamp_min(1).float()) + val_e.float()      # [B,S,K]
        signed = torch.sign(val_m.float()) * mag
        mass = val_p.sum(-1)                                                     # [B,S]
        exp_signed = (val_p * signed).sum(-1) / mass.clamp_min(1e-9)             # [B,S]
        return torch.stack([exp_signed, mass], -1)                              # [B,S,2]

    def readout(self, val_m, val_e, val_p, answer_slot, alive_p, written_p, num_operands,
                gold_m=None, gold_e=None) -> ArithmeticSolveResult:
        """Answer marginal at the (soft) answer pointer + optional gold logprob. Canonicalize
        the final values so same-value reps collide and exact gold-matching fires."""
        B = val_m.shape[0]
        SK = val_m.shape[1] * val_m.shape[2]
        flat_m, flat_e = canonicalize(val_m.reshape(B, SK), val_e.reshape(B, SK))
        # Choosing a register as the last answer implies it was written. Condition
        # its value law on presence rather than multiplying that event a second time.
        conditional = val_p / val_p.sum(-1, keepdim=True).clamp_min(torch.finfo(val_p.dtype).tiny)
        ans_m, ans_e, ans_p = _collide(flat_m, flat_e,
            (answer_slot.unsqueeze(-1) * conditional * alive_p[:, None, None]).reshape(B, SK))
        ans_p = ans_p * (ans_e.abs() < _EXP_OVERFLOW_LIMIT)
        failure_p = (1 - ans_p.sum(-1)).clamp(0, 1)
        pred_idx = ans_p.argmax(dim=-1, keepdim=True)
        answer_m = torch.gather(ans_m, -1, pred_idx).squeeze(-1)
        answer_e = torch.gather(ans_e, -1, pred_idx).squeeze(-1)
        gold_logprob = None
        if gold_m is not None:
            gold_logprob = gold_mass_logprob(ans_m, ans_e, ans_p, gold_m, gold_e, failure_p=failure_p)
        return ArithmeticSolveResult(answer_m, answer_e, ans_m, ans_e, ans_p, gold_logprob, failure_p)

    # ---- exact program evaluation (the hard one-hot corner of the soft executor) ----

    @torch.no_grad()
    def solve_program(self, operand_m, operand_e, expression_ops, num_operands):
        """Evaluate a bounded hard RPN program exactly.

        ``operand_m/operand_e`` ``[B, P]`` typed operands, ``expression_ops``
        ``[B, max_ops, 4]`` rows ``(op, left, right, target)``, ``num_operands`` ``[B]``
        -> ``(m[B], e[B], status[B])``. Reports the ``STATUS_*`` bits (invalid structure /
        exponent overflow / divide-by-zero) the soft distribution cannot carry, and
        zeroes the value on an invalid program. Same fixed-1e9 division and
        ``apply_binop`` math as the soft path.
        """
        device = operand_m.device
        B = operand_m.shape[0]
        n_slots = self.n_slots
        slots = self.slot_ids.to(device)
        m_long, e_long = operand_m.to(torch.long), operand_e.to(torch.long)
        zeros = torch.zeros(B, n_slots - m_long.shape[1], dtype=torch.long, device=device)
        slot_m = torch.cat((m_long, zeros), dim=1)
        slot_e = torch.cat((e_long, zeros), dim=1)

        n = num_operands.to(torch.long)
        available = slots.unsqueeze(0) < n.unsqueeze(1)
        produced = torch.zeros(B, n_slots, dtype=torch.bool, device=device)
        invalid = torch.zeros(B, dtype=torch.bool, device=device)
        div_zero = torch.zeros(B, dtype=torch.bool, device=device)
        saw_op = torch.zeros(B, dtype=torch.bool, device=device)
        last_target = (n - 1).clamp(min=0, max=n_slots - 1)

        for op_idx in range(self.max_ops):
            row = expression_ops[:, op_idx, :].to(torch.long)
            op_code, left_raw, right_raw, target_raw = row[:, 0], row[:, 1], row[:, 2], row[:, 3]
            left = left_raw.clamp(0, n_slots - 1)
            right = right_raw.clamp(0, n_slots - 1)
            target = target_raw.clamp(0, n_slots - 1)
            is_arith = ((op_code == OP_ADD) | (op_code == OP_SUB)
                        | (op_code == OP_MUL) | (op_code == OP_DIV))
            left_av = ((left_raw >= 0) & (left_raw < n_slots)
                       & torch.gather(available, 1, left.unsqueeze(1)).squeeze(1))
            right_av = ((right_raw >= 0) & (right_raw < n_slots)
                        & torch.gather(available, 1, right.unsqueeze(1)).squeeze(1))
            target_fresh = ~torch.gather(produced, 1, target.unsqueeze(1)).squeeze(1)
            target_in_range = ((target_raw >= n) & (target_raw < (n + self.max_ops))
                               & (target_raw >= 0) & (target_raw < n_slots))
            arithmetic_valid = is_arith & left_av & right_av & target_in_range & target_fresh
            row_valid = (op_code == OP_NOP) | arithmetic_valid
            prefix_valid = ~invalid
            active = prefix_valid & arithmetic_valid
            invalid = invalid | (~row_valid & prefix_valid)

            left_m = torch.gather(slot_m, 1, left.unsqueeze(1)).squeeze(1)
            left_e = torch.gather(slot_e, 1, left.unsqueeze(1)).squeeze(1)
            right_m = torch.gather(slot_m, 1, right.unsqueeze(1)).squeeze(1)
            right_e = torch.gather(slot_e, 1, right.unsqueeze(1)).squeeze(1)
            new_m, new_e, divzero = apply_binop(op_code, left_m, left_e, right_m, right_e,
                                               powers=self.powers_of_ten)

            write_mask = active.unsqueeze(1) & F.one_hot(target, n_slots).to(torch.bool)
            slot_m = torch.where(write_mask, new_m.unsqueeze(1), slot_m)
            slot_e = torch.where(write_mask, new_e.unsqueeze(1), slot_e)
            available = available | write_mask
            produced = produced | write_mask
            last_target = torch.where(active, target, last_target)
            saw_op = saw_op | active
            div_zero = div_zero | (active & divzero)

        result_m = torch.gather(slot_m, 1, last_target.unsqueeze(1)).squeeze(1)
        result_e = torch.gather(slot_e, 1, last_target.unsqueeze(1)).squeeze(1)
        overflow = saw_op & (result_e.abs() >= _EXP_OVERFLOW_LIMIT)
        valid_status = (div_zero.to(torch.long) * STATUS_DIVIDE_BY_ZERO
                        + overflow.to(torch.long) * STATUS_EXPONENT_OVERFLOW)
        status = torch.where(invalid, torch.full_like(valid_status, STATUS_INVALID_PROGRAM),
                             valid_status)
        result_m = torch.where(invalid, torch.zeros_like(result_m), result_m)
        result_e = torch.where(invalid, torch.zeros_like(result_e), result_e)
        return result_m, result_e, status


__all__ = ["ArithmeticSolver", "ArithmeticSolveResult", "canonicalize", "gold_mass_logprob",
           "STATUS_OK", "STATUS_INVALID_PROGRAM", "STATUS_EXPONENT_OVERFLOW",
           "STATUS_DIVIDE_BY_ZERO"]
