"""Exact differentiable CKY composition for uncertain CLUTRR edge labels."""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from embedded_programs.clutrr.algebra import EDGE_RELATIONS, INVALID, KinshipAlgebra


class KinshipExecutor(nn.Module):
    """Marginalize relation labels and latent binary bracketings exactly.

    Mass flows only through DEFINED compositions: at every span the INVALID column is dropped,
    so the result is the sum over all binary bracketings that are legal for the labeling, each
    weighted by the product of its edge beliefs; the final span is renormalized. This is the
    derivation-weighted pushforward normalized over legal derivations.
    Averaging over splits with an absorbing INVALID state was measured to collapse to 0 by
    chain length 6 even on oracle labels, because most bracketings pass through an undefined
    composition. The scalar from ``forward_with_legal_mass`` is survival of a
    uniformly sampled bracketing, not the probability an edge assignment has any
    legal derivation. The dropped mass is exposed as ``last_invalid_mass``.
    """

    def __init__(self, algebra: KinshipAlgebra | None = None):
        super().__init__()
        algebra = algebra or KinshipAlgebra()
        self.algebra = algebra
        for name in ('table', 'composition_kernel', 'edge_map'):
            self.register_buffer(name, algebra.tensors[name].detach().clone())

    def compose_beliefs(self, left: torch.Tensor, right: torch.Tensor, reduce: str = "sum") -> torch.Tensor:
        joint = torch.einsum("...i,...j->...ij", left, right).flatten(-2)
        kernel = self.composition_kernel.to(joint.dtype)
        if reduce == "sum":
            return joint @ kernel
        return (joint[..., :, None] * kernel).amax(-2)

    def _single(self, edge_beliefs: torch.Tensor, reduce: str = "sum") -> torch.Tensor:
        length = edge_beliefs.shape[0]
        spans: dict[tuple[int, int], torch.Tensor] = {
            (i, i + 1): edge_beliefs[i] @ self.edge_map.to(edge_beliefs.dtype)
            for i in range(length)
        }
        invalid = self.algebra.invalid_index
        for width in range(2, length + 1):
            for start in range(length - width + 1):
                end = start + width
                parts = torch.stack([self.compose_beliefs(spans[start, split], spans[split, end], reduce)
                                     for split in range(start + 1, end)])
                total = parts.sum(0) if reduce == "sum" else parts.amax(0)
                spans[start, end] = torch.cat([total[:invalid], total[:1] * 0, total[invalid + 1:]])
        final = spans[0, length]
        mass = final.sum()
        # The chart sums every binary bracketing. Divide by its Catalan count
        # before calling the legal partition a probability.
        bracketings = math.comb(2 * (length - 1), length - 1) // length
        legal_mass = (mass / bracketings).clamp(0., 1.)
        self.last_invalid_mass = float((1 - mass.clamp(max=1.)).detach())
        return final / mass.clamp_min(1e-30), legal_mass

    def forward_with_legal_mass(self, edge_beliefs: torch.Tensor, lengths: torch.Tensor | None = None,
                                reduce: str = "sum") -> tuple[torch.Tensor, torch.Tensor]:
        """Return the derivation-weighted answer law and mean bracketing survival.

        ``reduce="max"`` is the max-product chart: each answer is scored by its single most
        probable legal (labeling, bracketing), then normalized (the legal-MAP training control).
        """
        if lengths is None:
            lengths = torch.full((len(edge_beliefs),), edge_beliefs.shape[1], dtype=torch.long)
        rows = [self._single(edge_beliefs[i, :int(length)], reduce) for i, length in enumerate(lengths.tolist())]
        return torch.stack([row[0] for row in rows]), torch.stack([row[1] for row in rows])

    def forward(self, edge_beliefs: torch.Tensor, lengths: torch.Tensor | None = None,
                reduce: str = "sum") -> torch.Tensor:
        """Map ``[B,L,14]`` edge beliefs to ``[B,21]`` answer distributions."""
        return self.forward_with_legal_mass(edge_beliefs, lengths, reduce)[0]

    @torch.no_grad()
    def hard_argmax(self, labels: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        beliefs = F.one_hot(labels, len(self.algebra.edge_relations)).to(self.composition_kernel.dtype)
        return self(beliefs.to(self.table.device), lengths).argmax(-1)


_DEFAULT_ALGEBRA = None


def _algebra() -> KinshipAlgebra:
    global _DEFAULT_ALGEBRA
    if _DEFAULT_ALGEBRA is None:
        _DEFAULT_ALGEBRA = KinshipAlgebra()
    return _DEFAULT_ALGEBRA


def hard_answer_set(labels: tuple[str, ...] | list[str],
                    algebra: KinshipAlgebra | None = None) -> set[str]:
    """All answers reachable under all binary bracketings of one edge labeling."""
    algebra = algebra or _algebra()
    sequence = tuple(labels)

    @lru_cache(None)
    def span(start: int, end: int) -> frozenset[str]:
        if end == start + 1:
            return frozenset((sequence[start],))
        answers = set()
        for split in range(start + 1, end):
            answers.update(algebra.compose(left, right)
                           for left in span(start, split) for right in span(split, end))
        return frozenset(answers)

    answers = set(span(0, len(sequence)))
    # INVALID remains probability mass in the soft executor, but it is not a kinship answer.
    return answers - {INVALID} if answers - {INVALID} else answers


def fiber_width(target: str, length: int, algebra: KinshipAlgebra | None = None) -> int:
    """Count edge labelings whose all-bracketing answer set contains ``target``."""
    algebra = algebra or _algebra()
    return sum(target in hard_answer_set(labels, algebra)
               for labels in itertools.product(EDGE_RELATIONS, repeat=length))
