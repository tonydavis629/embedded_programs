"""Latent-step parser head, with a depth-invariant variant.

History: a parallel head with **per-step absolute** parameters (a distinct learned
cross-attn query, scratch address, and latent token for every step index) reaches
iid 0.916 but cannot generalize past its training depth — step-slots beyond the
deepest trained program are only ever seen as NOOP padding, so they learn "always
NOOP" (verified: at eval, step 8 -> 57% NOOP, step 9 -> 100% NOOP). That is the
classic transformer absolute-position length-extrapolation failure, in the
program-step dimension.

``depth_invariant=True`` removes the per-step/per-slot absolute parameters and uses
**shared learned bases + sinusoidal position encodings** instead:

* cross-attn query   = ``q_base`` (shared) + ``sinusoidal(step)``
* scratch slot key   = ``scratch_base`` (shared) + ``scratch_proj(latent_hidden[s])`` + ``sinusoidal(slot)``
* slot positional id = ``sinusoidal(slot)`` (no learned per-slot vector)
* latent tokens (in :class:`ParallelSolverHead`) = a shared ``[latent_per_step]`` block
  repeated per step; step identity comes from the LLM's RoPE position (extrapolatable).

So a step-slot at index 9 reuses the *same trained machinery* as index 5 at an
extrapolated (sinusoidal/RoPE) position — training on n<=8 can transfer to n9/n10,
the way numeric_range / lexical / distractor already generalize within depth. The
head stays parallel (no recurrence), so it does not reintroduce error compounding.

``joint_binding=True`` adds a **soft mutual-exclusion over leaf slots** — the
single-pass binding lever that beats the independent-argmax baseline (iid 0.914 ->
0.941). The leaf miss is a near-tie among *available* numbers (gold rank-2), and
independent per-step pointers can double-assign one leaf and starve its near-tie.
Every arithmetic expression is a tree, so each leaf is consumed at most once: damping
over-claimed leaf columns across all reads and renormalizing pushes the loser onto its
correct rank-2 leaf (:meth:`_leaf_capacity`). Parameter-free, differentiable, and a
no-op once binding is conflict-free; the gain lands on conflict-heavy bushy/deep
problems. (An in-head soft-recurrent variant with a "consumed" memory was tried and
refuted — it targeted the wrong failure mode, re-use rather than near-ties among
available numbers, and corrupted the soft mass; the joint constraint is the fix.)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from embedded_programs.gsm8k.program.op_head import OpReadHead


def mlp(in_dim: int, out_dim: int) -> nn.Module:
    """The one 2-layer GELU MLP shape every adapter block uses."""
    hidden = max(in_dim, out_dim)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


def sinusoidal(positions: torch.Tensor, d: int) -> torch.Tensor:
    """Fixed sinusoidal encoding of integer ``positions[...]`` -> ``[..., d]``.

    Deterministic function of position, so it is defined (and smooth) at indices never
    seen in training — the extrapolatable substitute for learned per-step embeddings.
    Accepts any leading shape (``[N]`` or ``[B, N]``).
    """
    half = d // 2
    freq = torch.exp(torch.arange(half, device=positions.device, dtype=torch.float32)
                     * (-math.log(10000.0) / max(half - 1, 1)))
    ang = positions.float().unsqueeze(-1) * freq                    # [..., half]
    pe = ang.new_zeros(*positions.shape, d)
    pe[..., :half] = ang.sin()
    pe[..., half:half + half] = ang.cos()
    return pe


def pointer_softmax(query: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor,
                    temp: float = 1.0) -> torch.Tensor:
    """Softmax of ``query[B,d]`` over slot ``keys[B,n_slots,d]`` (masked), at ``temp``
    (1.0 = as trained; >1 softens, <1 sharpens the binding)."""
    scores = (query.unsqueeze(1) * keys).sum(-1) / math.sqrt(query.shape[-1])   # [B,n_slots]
    scores = scores.masked_fill(~valid, float("-inf"))
    return torch.softmax(scores / temp, dim=-1)


class ParallelAdapters(nn.Module):
    """Emit ``P_op[B,T,n_ops]`` and ``P_left/right/tgt[B,T,n_slots]`` from latent steps."""

    def __init__(
        self,
        hidden_size: int,
        d_op: int,
        *,
        max_operands: int,
        max_ops: int,
        attn_dim: int = 256,
        n_ops: int = 6,
        cleanup_temp: float = 0.1,
        depth_invariant: bool = False,
        randomized_pe: bool = False,
        pe_max_pos: int = 32,
        pointer_temp: float = 1.0,
        content_only_keys: bool = False,
        joint_binding: bool = False,
        joint_iters: int = 3,
        value_grounded: bool = False,
        flat_inventory: list | None = None,
    ) -> None:
        super().__init__()
        self.op_read = OpReadHead(int(d_op), n_ops=int(n_ops))
        self.max_operands = int(max_operands)
        self.max_ops = int(max_ops)
        self.n_slots = self.max_operands + self.max_ops
        self.n_ops = int(n_ops)
        self.attn_dim = int(attn_dim)
        self.cleanup_temp = float(cleanup_temp)
        self.depth_invariant = bool(depth_invariant)
        # Joint binding: soft mutual-exclusion over leaf slots. Independent per-step argmax
        # can double-assign one leaf and miss its near-tie (rank-2); a leaf is consumed at
        # most once (every expression is a tree), so damping over-claimed leaf columns across
        # all reads and renormalizing pushes the loser onto its correct rank-2 leaf. The
        # de-risk Hungarian on frozen scores lifts iid answer-EM 0.927->0.950 / length +0.047,
        # scaling with the conflict rate (6%->14% iid->length).
        self.joint_binding = bool(joint_binding)
        self.joint_iters = int(joint_iters)
        # Randomized positional encodings (Ruoss et al. 2023): in training, step/slot
        # identities are sinusoids of a per-sample SORTED RANDOM subset of [0, pe_max_pos]
        # instead of arange. This decorrelates absolute step index from position, so the
        # op decision for a deep step cannot collapse to "this position = NOOP" (the
        # documented n9/n10 failure) — it must come from content, which extrapolates.
        self.randomized_pe = bool(randomized_pe)
        self.pe_max_pos = int(pe_max_pos)
        # Eval-time pointer softmax temperature (1.0 = as trained). >1 softens the
        # binding distribution (more hedging), <1 sharpens it. Probes whether the
        # learned residual is calibrated (softer helps) or noise (softer hurts).
        self.pointer_temp = float(pointer_temp)
        # Content-addressing: drop the positional slot PE so a scratch operand is
        # selected purely by content (the writing step's hidden-state key), never by
        # absolute slot position — the addressing that goes OOD at unseen depth.
        self.content_only_keys = bool(content_only_keys)
        # Value grounding: read scratch slots INTERLEAVED with execution, so each scratch key
        # carries its slot's CURRENT computed value (`ArithmeticSolver.value_features`). Gives the
        # intermediate read a salient, answer-correlated anchor the LLM's content-free step latent
        # cannot — the fix for answer-only n>=2 (leaves are token-grounded, intermediates were not).
        self.value_grounded = bool(value_grounded)
        d = self.attn_dim

        self.step_proj = self._mlp(hidden_size, d)      # latent step hidden -> step context
        self.leaf_key = nn.Linear(hidden_size, d)       # number rep -> leaf slot key
        self.k_proj = nn.Linear(hidden_size, d)
        self.v_proj = nn.Linear(hidden_size, d)
        self.step_mlp = self._mlp(2 * d, d)             # [question ctx, latent rep] -> step
        self.op_hv = self._mlp(d, self.op_read.d)
        self.q_left = self._mlp(d, d)
        self.q_right = self._mlp(d, d)
        self.q_tgt = self._mlp(d, d)
        if self.value_grounded:
            self.value_embed = self._mlp(2, d)          # (soft signed-logmag, mass) -> scratch key
        # Flat whole-program mixture over a fixed inventory (the reach control); None = typed head.
        from embedded_programs.gsm8k.reader.flat_program_head import FlatProgramMixture
        self.flat = (FlatProgramMixture(flat_inventory, d, n_ops=self.n_ops, max_ops=self.max_ops,
                                        n_slots=self.n_slots) if flat_inventory else None)

        if self.depth_invariant:
            # shared bases; step/slot identity comes from sinusoidal position (extrapolatable)
            self.q_base = nn.Parameter(torch.randn(d) * 0.02)
            self.scratch_base = nn.Parameter(torch.randn(d) * 0.02)
            self.scratch_proj = self._mlp(hidden_size, d)   # latent rep of the writing step -> scratch content
        else:
            # per-step / per-slot ABSOLUTE parameters (no depth extrapolation)
            self.step_q = nn.Parameter(torch.randn(max_ops, d) * 0.02)
            self.scratch_addr = nn.Parameter(torch.randn(max_ops, d) * 0.02)
            self.slot_pos = nn.Parameter(torch.randn(self.n_slots, d) * 0.02)

    _mlp = staticmethod(mlp)

    def _sinusoidal(self, positions: torch.Tensor) -> torch.Tensor:
        return sinusoidal(positions, self.attn_dim)

    def _positions(self, B: int, n: int, device) -> torch.Tensor:
        """Per-sample step/slot positions ``[B, n]``: a sorted random subset of
        ``[0, pe_max_pos]`` in training (randomized PE), else ``arange(n)``."""
        if self.training and self.randomized_pe:
            hi = max(self.pe_max_pos + 1, n)
            return torch.stack([torch.randperm(hi, device=device)[:n].sort().values
                                for _ in range(B)])                     # [B,n]
        return torch.arange(n, device=device).unsqueeze(0).expand(B, n)

    def _slot_keys(self, leaf_k: torch.Tensor, step_hidden: torch.Tensor, num_operands: torch.Tensor):
        """``[B, n_slots, d]`` keys: leaf reps for leaf slots, a scratch key for scratch
        slot ``num_operands + s``, plus a positional identity."""
        B = leaf_k.shape[0]
        device = leaf_k.device
        d = self.attn_dim
        slot_idx = torch.arange(self.n_slots, device=device).unsqueeze(0)        # [1,n_slots]
        is_leaf = slot_idx < num_operands.unsqueeze(1)                            # [B,n_slots]
        leaf_pad = torch.zeros(B, self.n_slots, d, device=device, dtype=leaf_k.dtype)
        leaf_pad[:, : self.max_operands] = leaf_k
        scratch_step = (slot_idx - num_operands.unsqueeze(1)).clamp(0, self.max_ops - 1)  # [B,n_slots]
        if self.depth_invariant:
            # scratch content = shared base + the LLM's latent rep of the writing step
            scratch_content = self.scratch_base.view(1, 1, d) + self.scratch_proj(step_hidden)  # [B,max_ops,d]
            scratch_sel = torch.gather(scratch_content, 1, scratch_step.unsqueeze(-1).expand(B, self.n_slots, d))
            keys = torch.where(is_leaf.unsqueeze(-1), leaf_pad, scratch_sel)
            if self.content_only_keys:
                return keys                                                       # pure content addressing
            slot_pe = self._sinusoidal(self._positions(B, self.n_slots, device)).to(keys.dtype)  # [B,n_slots,d]
            return keys + slot_pe
        scratch_sel = self.scratch_addr[scratch_step]                            # [B,n_slots,d]
        keys = torch.where(is_leaf.unsqueeze(-1), leaf_pad, scratch_sel)
        return keys + self.slot_pos.unsqueeze(0)

    def _pointer(self, query: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return pointer_softmax(query, keys, valid, self.pointer_temp)

    # ---- interleaved value-grounded reading (single LLM pass; head+solver interleave) ----

    def _slot_keys_split(self, leaf_k, step_hidden, num_operands):
        """Like :meth:`_slot_keys` but returns the LEAF and SCRATCH key parts separately (both
        already carrying the positional identity), so the interleaved reader can add each scratch
        slot's live value to its key before the pointer softmax. Returns
        ``(leaf_key_full[B,S,d], scratch_key[B,S,d], is_leaf[B,S])``."""
        B, d, device = leaf_k.shape[0], self.attn_dim, leaf_k.device
        slot_idx = torch.arange(self.n_slots, device=device).unsqueeze(0)
        is_leaf = slot_idx < num_operands.unsqueeze(1)
        leaf_pad = torch.zeros(B, self.n_slots, d, device=device, dtype=leaf_k.dtype)
        leaf_pad[:, : self.max_operands] = leaf_k
        scratch_step = (slot_idx - num_operands.unsqueeze(1)).clamp(0, self.max_ops - 1)
        if self.depth_invariant:
            scratch_content = self.scratch_base.view(1, 1, d) + self.scratch_proj(step_hidden)
            scratch = torch.gather(scratch_content, 1, scratch_step.unsqueeze(-1).expand(B, self.n_slots, d))
            pe = 0.0 if self.content_only_keys else \
                self._sinusoidal(self._positions(B, self.n_slots, device)).to(leaf_pad.dtype)
        else:
            scratch = self.scratch_addr[scratch_step]
            pe = self.slot_pos.unsqueeze(0)
        return leaf_pad + pe, scratch + pe, is_leaf

    def precompute(self, token_hidden, attention_mask, leaf_reps, num_operands, step_hidden):
        """Value-INDEPENDENT pieces for the interleaved reader: per-step context ``s``, ``p_op``,
        and the split slot keys. Everything that does not depend on the running values is done once
        (one LLM pass); only the scratch-key value term is recomputed per step."""
        B, d = step_hidden.shape[0], self.attn_dim
        latent = self.step_proj(step_hidden)
        k, v = self.k_proj(token_hidden), self.v_proj(token_hidden)
        if self.depth_invariant:
            q = self.q_base.view(1, 1, d) + self._sinusoidal(self._positions(B, self.max_ops, step_hidden.device)).to(latent.dtype)
        else:
            q = self.step_q.unsqueeze(0).expand(B, -1, -1)
        scores = (q @ k.transpose(1, 2) / math.sqrt(d)).masked_fill(~attention_mask.bool().unsqueeze(1), float("-inf"))
        s = self.step_mlp(torch.cat([torch.softmax(scores, -1) @ v, latent], -1))          # [B,T,d]
        p_op = self.op_read.cleanup_op(self.op_hv(s), temperature=self.cleanup_temp)        # [B,T,n_ops]
        leaf_key_full, scratch_key, is_leaf = self._slot_keys_split(
            self.leaf_key(leaf_reps), step_hidden, num_operands)
        return {"s": s, "p_op": p_op, "leaf_key": leaf_key_full, "scratch_key": scratch_key, "is_leaf": is_leaf}

    def pointers_step(self, t, pre, value_feat, num_operands):
        """Read/write pointers for step ``t`` with the scratch keys grounded in the slots' live
        values (``value_feat[B,S,2]`` from the solver). Leaves keep their token-grounded key."""
        scratch = pre["scratch_key"]
        if self.value_grounded and value_feat is not None:
            scratch = scratch + self.value_embed(value_feat)
        slot_key = torch.where(pre["is_leaf"].unsqueeze(-1), pre["leaf_key"], scratch)
        slot_idx = torch.arange(self.n_slots, device=slot_key.device).unsqueeze(0)
        nop = num_operands.unsqueeze(1)
        read_valid = slot_idx < (nop + t)
        write_valid = (slot_idx >= nop) & (slot_idx <= nop + t) & (slot_idx < self.n_slots)
        st = pre["s"][:, t]
        return (self._pointer(self.q_left(st), slot_key, read_valid),
                self._pointer(self.q_right(st), slot_key, read_valid),
                self._pointer(self.q_tgt(st), slot_key, write_valid))

    def _step_states(self, token_hidden, attention_mask, leaf_reps, num_operands, step_hidden):
        """Shared question/step encoding and slot keys for either posterior family."""
        B = step_hidden.shape[0]
        device = step_hidden.device
        d = self.attn_dim
        latent = self.step_proj(step_hidden)                                     # [B,max_ops,d]
        k = self.k_proj(token_hidden)
        v = self.v_proj(token_hidden)
        if self.depth_invariant:
            step_pe = self._sinusoidal(self._positions(B, self.max_ops, device)).to(latent.dtype)   # [B,max_ops,d]
            q = self.q_base.view(1, 1, d) + step_pe                                                  # [B,max_ops,d]
        else:
            q = self.step_q.unsqueeze(0).expand(B, -1, -1)
        scores = q @ k.transpose(1, 2) / math.sqrt(d)                            # [B,max_ops,T]
        scores = scores.masked_fill(~attention_mask.bool().unsqueeze(1), float("-inf"))
        ctx = torch.softmax(scores, -1) @ v                                      # [B,max_ops,d]
        s = self.step_mlp(torch.cat([ctx, latent], -1))                          # [B,max_ops,d]
        slot_key = self._slot_keys(self.leaf_key(leaf_reps), step_hidden, num_operands)  # [B,n_slots,d]
        return s, slot_key

    def _pointers(self, s, slot_key, num_operands):
        """Pointer distributions for states ``[B,T,d]`` over shared slot keys."""
        B, device = s.shape[0], s.device
        p_op = self.op_read.cleanup_op(self.op_hv(s), temperature=self.cleanup_temp)  # [B,max_ops,n_ops]
        slot_idx = torch.arange(self.n_slots, device=device).unsqueeze(0)        # [1,n_slots]
        nop = num_operands.unsqueeze(1)                                          # [B,1]
        p_lefts, p_rights, p_tgts = [], [], []
        for t in range(self.max_ops):
            read_valid = slot_idx < (nop + t)                                    # leaves + scratch < t
            write_valid = (slot_idx >= nop) & (slot_idx <= nop + t) & (slot_idx < self.n_slots)
            st = s[:, t]
            p_lefts.append(self._pointer(self.q_left(st), slot_key, read_valid))
            p_rights.append(self._pointer(self.q_right(st), slot_key, read_valid))
            p_tgts.append(self._pointer(self.q_tgt(st), slot_key, write_valid))
        return (p_op, torch.stack(p_lefts, 1), torch.stack(p_rights, 1),
                torch.stack(p_tgts, 1))

    def forward(self, token_hidden, attention_mask, leaf_reps, num_operands, step_hidden,
                joint_binding: bool | None = None):
        s, slot_key = self._step_states(
            token_hidden, attention_mask, leaf_reps, num_operands, step_hidden)
        if self.flat is not None:                      # reach control: one label per program
            return self.flat(s, num_operands)
        p_op, p_left, p_right, p_tgt = self._pointers(s, slot_key, num_operands)
        use_joint = self.joint_binding if joint_binding is None else bool(joint_binding)
        if use_joint:
            p_left, p_right = self._leaf_capacity(p_left, p_right, num_operands)
        return p_op, p_left, p_right, p_tgt

    def _leaf_capacity(self, p_left, p_right, num_operands):
        """Soft mutual-exclusion over leaf slots: each leaf is consumed ~once.

        Independent argmax can put two reads' mass on the same leaf and starve its near-tie.
        Couple all 2*max_ops reads (left+right over steps): repeatedly damp each leaf column by
        ``1/max(1, usage)`` (its total claimed mass) and renormalize per read, so an over-claimed
        leaf's mass flows to each read's next-best slot — the loser's rank-2 (correct) leaf. Acts
        on the already causal-masked softmax pointers (preserves zeros on invalid slots), is fully
        differentiable, and needs no gold. Near-identity once binding is conflict-free."""
        B, T, S = p_left.shape
        device = p_left.device
        leaf_col = torch.arange(S, device=device).view(1, 1, S) < num_operands.view(B, 1, 1)  # [B,1,S]
        reads = torch.cat([p_left, p_right], dim=1)                       # [B,2T,S]
        for _ in range(self.joint_iters):
            usage = (reads * leaf_col).sum(1, keepdim=True)               # [B,1,S] mass claimed per leaf
            damp = torch.where(leaf_col, 1.0 / usage.clamp_min(1.0), torch.ones_like(usage))
            reads = reads * damp
            reads = reads / reads.sum(-1, keepdim=True).clamp_min(1e-9)   # renorm each read to a distribution
        return reads[:, :T], reads[:, T:]


__all__ = ["ParallelAdapters", "mlp", "sinusoidal", "pointer_softmax"]
