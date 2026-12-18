"""Op-read head: a frozen fixed-weight linear classifier over the op vocabulary.

The parser emits a ``d``-dim "op vector" per step; this head reads which operation it encodes by
projecting it (cosine similarity) onto ``n_ops`` frozen near-orthogonal random directions, then
softmax -> ``P_op``. The directions are fixed (seeded), so this is a plain fixed-weight head — the
trained ``op_hv`` MLP simply learns to point at them. (Historically framed as VSA "codebook
cleanup"; there is no hypervector binding here, just a frozen random projection.)
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Soft ``P_op`` vocabulary (distinct from the hard expression op-codes in ``compilers._ops``):
# the executor consumes a distribution over these indices. ADD/SUB/MUL/DIV = 0..3.
N_OPS = 6
OP_INIT = 4
OP_NOOP = 5


class OpReadHead(nn.Module):
    """Frozen fixed-weight op classifier: a ``d``-dim op vector -> softmax over ``n_ops`` via cosine."""

    def __init__(self, d: int = 1024, *, n_ops: int = N_OPS, seed: int = 20260530) -> None:
        super().__init__()
        self.d = int(d)
        self.n_ops = int(n_ops)
        # ``n_ops`` fixed bipolar {-1,+1} directions, drawn first from a seeded generator — the same
        # seed and draw order as the historical codebook, so a trained checkpoint's ``op_hv`` MLP
        # keeps pointing at identical directions (behavior preserved, no retraining / re-export).
        gen = torch.Generator().manual_seed(int(seed))
        ops = torch.randint(0, 2, (self.n_ops, self.d), generator=gen).to(torch.float32) * 2 - 1
        self.register_buffer("op", ops, persistent=True)

    def op_sims(self, vec: torch.Tensor) -> torch.Tensor:
        """Cosine of ``vec[..., d]`` against each op direction -> ``[..., n_ops]``."""
        v = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        op = self.op / self.op.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return v @ op.t()

    def cleanup_op(self, vec: torch.Tensor, temperature: float = 1.0, bias=None) -> torch.Tensor:
        """Soft distribution over ops from a (noisy) op vector.

        ``bias[n_ops]`` is added to the similarities before the softmax. Its use is the
        annealed NOP prior: op mass on a NOP index is never written, so it can only pay off
        once the shallower program already places gold at the answer pointer — which from a
        cold start it never does, and the measured consequence is p(NOP) ~ 4e-4 at every
        step (the head always spends its full op budget). Biasing NOP up early and annealing
        the bias away lets a program buy depth instead of being charged for it.
        """
        sims = self.op_sims(vec)
        if bias is not None:
            sims = sims + bias.to(sims.dtype)
        return torch.softmax(sims / float(temperature), dim=-1)


__all__ = ["OpReadHead", "N_OPS", "OP_INIT", "OP_NOOP"]
