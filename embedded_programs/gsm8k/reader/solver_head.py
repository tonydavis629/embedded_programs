"""Glue: LLM hidden states -> parser head -> soft executor -> answer.

``ParallelSolverHead`` owns the parser :class:`ParallelAdapters` and the reference
:class:`ArithmeticSolver`. It takes the frozen-LLM(+LoRA) hidden states for one forward
pass and returns the soft program distributions plus the executor's answer.
:func:`arith_loss` is the answer-CE primary with masked op/pointer aux.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.program.program_distribution import ProgramDistribution
from embedded_programs.gsm8k.reader.adapters import ParallelAdapters
from embedded_programs.gsm8k.reader.constant_bank import ConstantLeafBank
from embedded_programs.gsm8k.reader.event_pool import pool_event_reps
from embedded_programs.gsm8k.reader.implicit_operand_reader import (
    ImplicitOperandReader,
)
from embedded_programs.gsm8k.reader.number_reader import (
    NeuralNumberValueReader,
)

_EPS = 1e-12


class ParallelSolverHead(nn.Module):
    """Parser head + soft executor over a fixed slot/op domain."""

    def __init__(
        self,
        hidden_size: int,
        *,
        d_op: int = 1024,
        max_operands: int = 7,
        max_ops: int = 6,
        top_k: int = 8,
        k_in: int | None = None,
        attn_dim: int = 256,
        n_ops: int = 6,
        latent_per_step: int = 1,
        depth_invariant: bool = False,
        randomized_pe: bool = False,
        pe_max_pos: int = 32,
        content_only_keys: bool = False,
        joint_binding: bool = False,
        joint_iters: int = 3,
        neural_value_reader: bool = False,
        implicit_operands: int = 0,
        value_grounded: bool = False,
        constants=None,
        tokenizer=None,
        flat_inventory: list | None = None,
    ) -> None:
        super().__init__()
        self.max_operands = int(max_operands)
        self.max_ops = int(max_ops)
        self.n_slots = self.max_operands + self.max_ops
        self.n_ops = int(n_ops)
        self.latent_per_step = int(latent_per_step)
        self.n_latent = self.max_ops * self.latent_per_step
        self.depth_invariant = bool(depth_invariant)
        if flat_inventory is not None and value_grounded:
            raise ValueError("whole-program inventories cannot use the coordinate value-grounded head")
        self.adapters = ParallelAdapters(
            hidden_size, d_op, max_operands=max_operands, max_ops=max_ops,
            attn_dim=attn_dim, n_ops=n_ops, depth_invariant=depth_invariant,
            randomized_pe=randomized_pe, pe_max_pos=pe_max_pos,
            content_only_keys=content_only_keys,
            joint_binding=joint_binding, joint_iters=joint_iters,
            value_grounded=value_grounded, flat_inventory=flat_inventory)
        self.value_grounded = bool(value_grounded)
        # k_in = operand cross-product width. It bounds how many (m,e) hypotheses each operand
        # feeds into a step; from a cold init the correct multi-step intermediate carries little
        # mass and is pruned when k_in is small, zeroing the answer-gradient path (the answer-only
        # underfit plateau). Raising it past that barrier is the answer-only recipe lever;
        # default None = k_in=top_k (the deployed setting, behaviour unchanged).
        self.solver = ArithmeticSolver(self.n_slots, max_ops, top_k=top_k, k_in=k_in, n_ops=n_ops)
        # When set, operand VALUES come from a learned read of the number spans' hidden
        # states (no deterministic digit parser); else they are supplied by the caller
        # (the data builder at train, the in-graph extractor at deploy).
        if neural_value_reader and tokenizer is None:
            raise ValueError("neural_value_reader requires a tokenizer (for the digit-target LUT)")
        self.value_reader = (
            NeuralNumberValueReader(hidden_size, tokenizer, n_groups=max_operands)
            if neural_value_reader else None)
        # Implicit operands: scaling words ("double"/"half") that name a value with no digit.
        # A learned reader supplies the missing leaf (presence + neural magnitude); the binding
        # head picks ×/÷. They occupy the leaf slots right after the explicit numbers.
        self.n_implicit = int(implicit_operands)
        self.implicit_reader = (
            ImplicitOperandReader(hidden_size, n_implicit=implicit_operands)
            if implicit_operands > 0 else None)
        # Fixed-value leaves (percent's 100, halves' 2) with learned binding keys. They eat
        # leaf budget, so the extractor is only allowed ``max_text`` text numbers and the
        # bank takes the slots straight after them.
        self.const_bank = ConstantLeafBank(hidden_size, constants) if constants else None
        self.max_text = self.max_operands - (len(self.const_bank) if self.const_bank else 0)
        # In-pass latent "program-step" tokens appended after the question so the LLM
        # resolves the program in one forward pass; the last token of each step's group
        # is read as that step's context. depth_invariant: ONE shared `latent_per_step`
        # block repeated across steps (step identity from the LLM's RoPE position, so it
        # extrapolates to unseen depths); otherwise a distinct per-step block.
        n_emb = self.latent_per_step if self.depth_invariant else self.n_latent
        self.latent_tokens = nn.Parameter(torch.randn(n_emb, hidden_size) * 0.02)

    def inject_latent(self, inputs_embeds, attention_mask):
        """Append the latent program-step tokens right after each row's real tokens.

        All ``n_latent = max_ops * latent_per_step`` tokens are appended contiguously
        (so default arange RoPE positions stay correct per row; the original right-
        padding shifts behind them and stays masked). Returns ``(embeds, mask,
        step_pos)`` where ``step_pos[B, max_ops]`` are the columns to read — the LAST
        token of each step's group, the most-computed one.
        """
        B, T, H = inputs_embeds.shape
        device = inputs_embeds.device
        K, nlat = self.latent_per_step, self.n_latent
        real_len = attention_mask.long().sum(1)                                  # [B]
        emb = torch.cat([inputs_embeds, inputs_embeds.new_zeros(B, nlat, H)], 1)
        attn = torch.cat([attention_mask, attention_mask.new_zeros(B, nlat)], 1)
        all_pos = real_len.view(B, 1) + torch.arange(nlat, device=device).view(1, -1)  # [B,nlat]
        # Scale the learnable latent directions to the batch's mean real-token
        # embedding norm so the LLM actually attends to them from step 1 (a tiny
        # 0.02-init embedding would be near-invisible next to real tokens).
        tok_norm = inputs_embeds.norm(dim=-1)                                    # [B,T]
        mean_norm = (tok_norm * attention_mask).sum() / attention_mask.sum().clamp_min(1)
        # depth_invariant: a shared [K] block repeated per step (step identity comes
        # from the LLM's RoPE position, not a per-step embedding -> extrapolatable).
        base = self.latent_tokens.repeat(self.max_ops, 1) if self.depth_invariant else self.latent_tokens
        lt = base / base.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = (lt * mean_norm).to(emb.dtype).unsqueeze(0).expand(B, -1, -1)
        emb = emb.scatter(1, all_pos.unsqueeze(-1).expand(B, nlat, H), latent)
        attn = attn.scatter(1, all_pos, torch.ones_like(all_pos))
        # read the last token of each step's K-group as that step's context
        step_pos = real_len.view(B, 1) + (torch.arange(self.max_ops, device=device).view(1, -1) + 1) * K - 1
        return emb, attn, step_pos

    @staticmethod
    def gather_steps(hidden, step_pos):
        """Gather per-step latent hidden states ``[B, max_ops, H]`` at ``step_pos``."""
        H = hidden.shape[-1]
        return torch.gather(hidden, 1, step_pos.unsqueeze(-1).expand(-1, -1, H))

    def read(
        self,
        token_hidden,
        attention_mask,
        leaf_m,
        leaf_e,
        num_operands,
        *,
        input_positions=None,
        leaf_reps=None,
        step_hidden=None,
        num_implicit=None,
        read_implicit_values=False,
        use_constants: bool = True,
        joint_binding: bool | None = None,
    ) -> dict:
        """Reader half: hidden states -> a program law plus effective operands.

        The inventory branch returns ``program_distribution``. The coordinate branch
        returns ``p_op/p_left/p_right/p_tgt`` for the approximate marginal-register solver.

        Shared by the membrane (:meth:`forward`, which then runs the *differentiable*
        solver) and the GRPO trainer (which instead samples committed programs from these
        same categoricals and calls the *hard* :meth:`ArithmeticSolver.solve_program` tool).
        The value/implicit reads happen HERE so both seams bind over identical operands;
        the pointer validity masks live inside the adapters' masked softmax, so the
        returned ``p_*`` already zero out invalid slots (sampling them is auto-valid).
        """
        leaf_reps, leaf_m, leaf_e, num_operands, value_logits, implicit_out = self._read_prep(
            token_hidden, attention_mask, leaf_m, leaf_e, num_operands,
            input_positions=input_positions, leaf_reps=leaf_reps, step_hidden=step_hidden,
            num_implicit=num_implicit, read_implicit_values=read_implicit_values,
            use_constants=use_constants)
        law = self.adapters(
            token_hidden, attention_mask, leaf_reps, num_operands, step_hidden,
            joint_binding=joint_binding)
        program = ({"program_distribution": law} if isinstance(law, ProgramDistribution)
                   else dict(zip(("p_op", "p_left", "p_right", "p_tgt"), law)))
        return {
            **program,
            "leaf_m": leaf_m, "leaf_e": leaf_e, "num_operands": num_operands,
            "leaf_reps": leaf_reps, "value_logits": value_logits, "implicit": implicit_out,
        }

    def _read_prep(self, token_hidden, attention_mask, leaf_m, leaf_e, num_operands, *,
                   input_positions=None, leaf_reps=None, step_hidden=None,
                   num_implicit=None, read_implicit_values=False, use_constants=True):
        """Value-independent reader prep: leaf reps, learned value read, implicit operands.
        Shared by :meth:`read` (parallel) and :meth:`_forward_value_grounded` (interleaved)."""
        if leaf_reps is None:
            if input_positions is None:
                raise ValueError("provide input_positions or precomputed leaf_reps")
            leaf_reps, _ = pool_event_reps(token_hidden, input_positions, n_groups=self.max_text)
        if step_hidden is None:
            raise ValueError("latent-native head requires step_hidden (latent program-step reps)")
        value_logits = None
        if self.value_reader is not None:
            if input_positions is None:
                raise ValueError("neural value reader needs input_positions (number spans)")
            value_logits = self.value_reader(token_hidden, input_positions)
            read_m, read_e = self.value_reader.decode(value_logits)
            pad = self.n_slots - self.max_operands
            leaf_m = torch.cat([read_m, read_m.new_zeros(read_m.shape[0], pad)], dim=1)
            leaf_e = torch.cat([read_e, read_e.new_zeros(read_e.shape[0], pad)], dim=1)
        if self.const_bank is not None and use_constants:
            leaf_reps, leaf_m, leaf_e, num_operands = self.const_bank(
                leaf_reps, leaf_m, leaf_e, num_operands)
        elif self.const_bank is not None:
            # Rehearsal of a text-only arithmetic checkpoint: retain the widened static
            # shape but keep constant slots absent under ``num_operands``.
            C = len(self.const_bank)
            leaf_reps = torch.cat(
                [leaf_reps, leaf_reps.new_zeros(leaf_reps.shape[0], C, leaf_reps.shape[2])], 1)
        implicit_out = None
        if self.implicit_reader is not None:
            implicit_out = self.implicit_reader(token_hidden, attention_mask)
            if num_implicit is None:
                present, _, _ = ImplicitOperandReader.decode(implicit_out)
                num_implicit = present.long().sum(1).clamp(max=self.max_operands)
                num_operands = (num_operands + num_implicit).clamp(max=self.max_operands)
                read_implicit_values = True
            leaf_reps, leaf_m, leaf_e = self._place_implicit(
                implicit_out, num_implicit, num_operands, leaf_reps, leaf_m, leaf_e,
                read_values=read_implicit_values)
        return leaf_reps, leaf_m, leaf_e, num_operands, value_logits, implicit_out

    def forward(
        self,
        token_hidden,
        attention_mask,
        leaf_m,
        leaf_e,
        num_operands,
        *,
        input_positions=None,
        leaf_reps=None,
        step_hidden=None,
        gold_m=None,
        gold_e=None,
        num_implicit=None,
        read_implicit_values=False,
        use_constants: bool = True,
        joint_binding: bool | None = None,
    ) -> dict:
        if self.adapters.flat is not None and (gold_m is not None or gold_e is not None):
            raise ValueError("whole-program execution takes no answers; call answer_nll after forward")
        if self.value_grounded:
            return self._forward_value_grounded(
                token_hidden, attention_mask, leaf_m, leaf_e, num_operands,
                input_positions=input_positions, leaf_reps=leaf_reps, step_hidden=step_hidden,
                gold_m=gold_m, gold_e=gold_e, num_implicit=num_implicit,
                read_implicit_values=read_implicit_values, use_constants=use_constants)
        r = self.read(
            token_hidden, attention_mask, leaf_m, leaf_e, num_operands,
            input_positions=input_positions, leaf_reps=leaf_reps, step_hidden=step_hidden,
            num_implicit=num_implicit, read_implicit_values=read_implicit_values,
            use_constants=use_constants, joint_binding=joint_binding)
        if "program_distribution" in r:
            execution = r["program_distribution"].execute(
                self.solver, r["leaf_m"], r["leaf_e"], r["num_operands"])
            return {**r, "program_execution": execution, "result": execution.result}
        result = self.solver(
            r["leaf_m"], r["leaf_e"], r["num_operands"],
            r["p_op"], r["p_left"], r["p_right"], r["p_tgt"],
            gold_m=gold_m, gold_e=gold_e)
        return {
            "result": result,
            "p_op": r["p_op"],
            "p_left": r["p_left"],
            "p_right": r["p_right"],
            "p_tgt": r["p_tgt"],
            "leaf_m": r["leaf_m"], "leaf_e": r["leaf_e"], "num_operands": r["num_operands"],
            "value_logits": r["value_logits"],
            "implicit": r["implicit"],
        }

    def _forward_value_grounded(self, token_hidden, attention_mask, leaf_m, leaf_e, num_operands, *,
                                input_positions=None, leaf_reps=None, step_hidden=None,
                                gold_m=None, gold_e=None, num_implicit=None,
                                read_implicit_values=False, use_constants=True):
        """Interleaved value-grounded reader: one LLM pass, then step-by-step the head reads with
        scratch keys carrying each slot's live value and the solver executes — so an intermediate
        read has a salient, answer-correlated anchor. ``joint_binding`` is not applied here (it
        couples reads across steps, which the interleaving replaces with live value grounding)."""
        leaf_reps, leaf_m, leaf_e, num_operands, value_logits, implicit_out = self._read_prep(
            token_hidden, attention_mask, leaf_m, leaf_e, num_operands,
            input_positions=input_positions, leaf_reps=leaf_reps, step_hidden=step_hidden,
            num_implicit=num_implicit, read_implicit_values=read_implicit_values,
            use_constants=use_constants)
        pre = self.adapters.precompute(token_hidden, attention_mask, leaf_reps, num_operands, step_hidden)
        state = self.solver.init_state(leaf_m, leaf_e, num_operands, dtype=pre["p_op"].dtype)
        p_lefts, p_rights, p_tgts = [], [], []
        for t in range(self.max_ops):
            vfeat = self.solver.value_features(state[0], state[1], state[2])   # from values written so far
            pl, pr, pt = self.adapters.pointers_step(t, pre, vfeat, num_operands)
            state = self.solver._step(*state, pre["p_op"][:, t], pl, pr, pt, gold_m, gold_e)
            p_lefts.append(pl); p_rights.append(pr); p_tgts.append(pt)
        result = self.solver.readout(*state, gold_m, gold_e)
        return {
            "result": result, "p_op": pre["p_op"],
            "p_left": torch.stack(p_lefts, 1), "p_right": torch.stack(p_rights, 1),
            "p_tgt": torch.stack(p_tgts, 1), "leaf_m": leaf_m, "leaf_e": leaf_e,
            "num_operands": num_operands, "value_logits": value_logits, "implicit": implicit_out,
        }

    def _place_implicit(self, imp, num_implicit, num_operands, leaf_reps, leaf_m, leaf_e,
                        *, read_values):
        """Place implied operands into the leaf slots right after the explicit numbers.

        The j-th reader query fills leaf slot ``num_operands - num_implicit + j``: its attended
        rep becomes that slot's binding key, and (deploy only) its decoded single digit becomes the
        slot's value. Branch-free masked writes keep the graph static/ONNX-able. ``num_operands`` is
        unchanged here — it already counts the implicit operands (set by the caller/deploy gate).
        """
        B, S = leaf_reps.shape[0], self.max_operands
        device = leaf_reps.device
        num_explicit = (num_operands - num_implicit).clamp(min=0)              # [B]
        slot_ar = torch.arange(S, device=device).view(1, S)                    # [1,S]
        _, read_m, read_e = ImplicitOperandReader.decode(imp)                  # [B,n_implicit]
        rep = imp["rep"]                                                       # [B,n_implicit,H]
        pad = leaf_m.shape[1] - S
        for j in range(self.n_implicit):
            slot = num_explicit + j                                            # [B]
            active = (j < num_implicit)                                        # [B] bool
            oh = (slot_ar == slot.view(B, 1)) & active.view(B, 1)              # [B,S]
            ohf = oh.unsqueeze(-1).to(leaf_reps.dtype)
            leaf_reps = leaf_reps * (1 - ohf) + rep[:, j:j + 1, :] * ohf
            if read_values:
                ohl = torch.cat([oh, oh.new_zeros(B, pad)], 1).to(leaf_m.dtype)  # [B,n_slots]
                leaf_m = leaf_m * (1 - ohl) + read_m[:, j:j + 1] * ohl
                leaf_e = leaf_e * (1 - ohl) + read_e[:, j:j + 1] * ohl
        return leaf_reps, leaf_m, leaf_e


def _ptr_ce(prob, target, mask) -> torch.Tensor:
    """Masked NLL of a pointer distribution; ``target`` may be -100 where masked."""
    safe = target.clamp_min(0)
    nll = -torch.log(prob.gather(-1, safe.unsqueeze(-1)).squeeze(-1) + _EPS)  # [B,T]
    m = mask.to(prob.dtype)
    return (nll * m).sum() / m.sum().clamp_min(1.0)


def scaffold_ce(
    outputs: dict,
    targets: dict,
    *,
    w_op: float = 0.5,
    w_ptr: float = 0.5,
) -> dict:
    """Masked op + pointer CE — the program *scaffold*, no answer term. Eligible rows only.

    The single source of truth for the supervised scaffold: the membrane (:func:`arith_loss`)
    and the GRPO trainer both call this so the op/pointer CE is byte-identical and only the
    ANSWER seam differs between the two arms. ``targets`` holds ``op_per_step/left_target/
    right_target/tgt_target`` ``[B,max_ops]``, ``step_mask[B,max_ops]`` and ``eligible[B]``.
    An optional ``scaffold_keep[B]`` (supervision-fraction arms) zeroes the scaffold on
    keep=False rows — the answer term in :func:`arith_loss` is deliberately NOT gated by it.
    """
    p_op = outputs["p_op"]
    elig_b = targets["eligible"].bool()                             # [B]
    keep = targets.get("scaffold_keep")
    if keep is not None:
        elig_b = elig_b & keep.bool()
    elig = elig_b.to(p_op.dtype)

    # op CE over all steps (real -> op 0..3, padding -> NOOP), eligible+kept rows only.
    op_t = targets["op_per_step"]
    op_nll = -torch.log(p_op.gather(-1, op_t.unsqueeze(-1)).squeeze(-1) + _EPS)  # [B,T]
    op_mask = elig.unsqueeze(1).expand_as(op_nll)
    op_loss = (op_nll * op_mask).sum() / op_mask.sum().clamp_min(1.0)

    step_mask = targets["step_mask"] & elig_b.unsqueeze(1)
    ptr_loss = (
        _ptr_ce(outputs["p_left"], targets["left_target"], step_mask)
        + _ptr_ce(outputs["p_right"], targets["right_target"], step_mask)
        + _ptr_ce(outputs["p_tgt"], targets["tgt_target"], step_mask)
    ) / 3.0
    return {"op": op_loss, "ptr": ptr_loss, "scaffold": w_op * op_loss + w_ptr * ptr_loss}


def fiber_variant_logps(outputs: dict, fiber: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-variant program log-prob under the head's step posteriors.

    ``fiber`` packs per-item program variants in head-vocab target space (built by
    :func:`parallel_targets` from searched fiber members): ``op/left/right/tgt
    [B, V, S]`` (pointer ``-100`` = no term; the op NOOP tail IS a term, so variant
    length is part of ``P(z|x)``) and ``vmask [B, V]`` marking real variants.
    Returns ``(logp [B, V], vmask [B, V])`` with masked variants at ~-inf.
    """
    if "program_distribution" in outputs:
        raise ValueError("whole-program laws use exact answer NLL, not a coordinate fiber likelihood")
    B, V, S = fiber["op"].shape

    def term(p, idx):
        lp = torch.log(p + _EPS).unsqueeze(1).expand(B, V, S, p.shape[-1])
        g = lp.gather(3, idx.clamp_min(0).unsqueeze(-1)).squeeze(-1)          # [B,V,S]
        return (g * (idx >= 0).to(g.dtype)).sum(-1)                          # [B,V]

    logp = (term(outputs["p_op"], fiber["op"]) + term(outputs["p_left"], fiber["left"])
            + term(outputs["p_right"], fiber["right"]) + term(outputs["p_tgt"], fiber["tgt"]))
    vmask = fiber["vmask"].bool()
    logp = logp.masked_fill(~vmask, torch.finfo(logp.dtype).min / 4)
    return logp, vmask


def fiber_mml_loss(outputs: dict, fiber: dict) -> torch.Tensor:
    """Marginal likelihood over the (self-)supervised answer fiber — the M-step of
    self-scaffolding EM.

    ``−log Σ_v P(z_v|x)`` per item — Fisher-identity credit assignment restricted to the
    found fiber, with exact per-program prior weights (softmax of the per-variant
    log-probs inside the logsumexp), NOT hard-EM. Averaged over items with ≥1 variant;
    empty-fiber items contribute nothing here (the answer-marginal calibration term in
    :func:`arith_loss` still covers them).
    """
    logp, vmask = fiber_variant_logps(outputs, fiber)
    has = vmask.any(1)
    per = -torch.logsumexp(logp, dim=1)                                       # [B]
    per = torch.where(has, per, torch.zeros_like(per))
    return per.sum() / has.to(per.dtype).sum().clamp_min(1.0)


def answer_nll(outputs: dict, targets: dict) -> torch.Tensor:
    """Per-row answer-only NLL under the law actually executed by the head."""
    if "program_execution" in outputs:
        return -outputs["program_execution"].log_prob(targets["gold_m"], targets["gold_e"])
    return -outputs["result"].gold_logprob


def arith_loss(
    outputs: dict,
    targets: dict,
    *,
    w_ans: float = 1.0,
    w_op: float = 0.5,
    w_ptr: float = 0.5,
) -> dict:
    """Answer CE under the selected execution law + the masked
    op/pointer scaffold (:func:`scaffold_ce`). Eligible samples only.

    The learned value reader's digit/sign/exponent CE is computed separately (it needs
    ``input_ids``), see the trainer.
    """
    ans_nll = answer_nll(outputs, targets)
    elig = targets["eligible"].to(ans_nll.dtype)                    # [B]
    ans_loss = (ans_nll * elig).sum() / elig.sum().clamp_min(1.0)

    if "program_distribution" in outputs:
        if w_op or w_ptr:
            raise ValueError("whole-program training requires w_op=w_ptr=0 (answer supervision only)")
        zero = ans_loss.new_zeros(())
        sc = {"op": zero, "ptr": zero, "scaffold": zero}
    else:
        sc = scaffold_ce(outputs, targets, w_op=w_op, w_ptr=w_ptr)
    total = w_ans * ans_loss + sc["scaffold"]
    return {"total": total, "ans": ans_loss, "op": sc["op"], "ptr": sc["ptr"]}


__all__ = ["ParallelSolverHead", "arith_loss", "scaffold_ce", "fiber_mml_loss",
           "fiber_variant_logps", "answer_nll"]
