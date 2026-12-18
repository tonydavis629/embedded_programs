"""Leaves the question never wrote as digits: a fixed value list with learned keys.

A word problem's program routinely reads a number that appears nowhere in its text — the
100 a percentage divides by, the 2 in "half as many", the 60 in "minutes per hour". The
extractor cannot find them because there is nothing to find, so the executor carries them
as extra leaf slots whose *values are fixed* and whose *binding key is learned*: the
pointer still has to decide whether this step reads the text's 43 or the bank's 100, and
that decision is the only thing training moves.

They sit in the leaf slots directly after the numbers the extractor found. That ordering
is load-bearing: a text slot keeps its index, so slot ``i`` names the same role in every
instantiation of one template, which is what lets the offline certifier intersect one
group's answer fibers slot-by-slot.

:data:`DEFAULT_CONSTANTS` is the one source of truth for which values are in the bank —
the certifier searches over exactly this list, so a mismatch would supervise the model
with programs it cannot execute.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.gsm8k.program.arithmetic_solver import canonicalize

# Small and deliberate. Each earns its slot by appearing in the programs of a whole class
# of word problems (percent, halves/doubles, unit conversion), and each extra value widens
# every row's search and every step's pointer, so the bank is not a place to be generous.
DEFAULT_CONSTANTS = (1, 2, 100)


def constant_me(values=DEFAULT_CONSTANTS):
    """The bank's canonical ``(mantissa, exponent)`` encoding — one source of truth.

    The shared executor now consumes equivalent representations identically. Keeping one
    canonical bank encoding still makes caches and diagnostics stable.
    """
    v = torch.tensor([int(x) for x in values], dtype=torch.long)
    return canonicalize(v, torch.zeros_like(v))


def place_constant_values(leaf_m, leaf_e, num_text, const_m, const_e):
    """Shared tensor placement for the learned reader and the text-tool interface."""
    slots = torch.arange(leaf_m.shape[1], device=leaf_m.device).view(1, -1)
    for j in range(len(const_m)):
        hit = slots == (num_text + j).view(-1, 1)
        leaf_m = torch.where(hit, const_m[j], leaf_m)
        leaf_e = torch.where(hit, const_e[j], leaf_e)
    return leaf_m, leaf_e, num_text + len(const_m)


class ConstantLeafBank(nn.Module):
    """Place ``C`` fixed-value leaves after each row's text numbers. Branch-free."""

    def __init__(self, hidden_size: int, values=DEFAULT_CONSTANTS) -> None:
        super().__init__()
        self.values = tuple(int(v) for v in values)
        m, e = constant_me(self.values)
        self.register_buffer("const_m", m, persistent=False)
        self.register_buffer("const_e", e, persistent=False)
        self.keys = nn.Parameter(torch.randn(len(self.values), hidden_size) * 0.02)

    def __len__(self) -> int:
        return len(self.values)

    def forward(self, leaf_reps, leaf_m, leaf_e, num_text):
        """``(leaf_reps[B,W,H], leaf_m[B,S], leaf_e[B,S], num_text[B])`` ->
        the same widened by ``C`` slots, plus ``num_operands = num_text + C``.

        ``leaf_reps`` comes in at the extractor's text width and leaves at the head's full
        leaf width; ``leaf_m / leaf_e`` keep the executor's slot width and are written in
        place. Every write is a masked blend so the graph stays shape-static.
        """
        B, W, H = leaf_reps.shape
        C = len(self.values)
        device = leaf_reps.device
        reps = torch.cat([leaf_reps, leaf_reps.new_zeros(B, C, H)], 1)          # [B,W+C,H]
        slot_r = torch.arange(W + C, device=device).view(1, W + C)
        for j in range(C):
            at = (num_text + j).view(B, 1)
            hit_r = (slot_r == at).unsqueeze(-1).to(reps.dtype)                 # [B,W+C,1]
            reps = reps * (1 - hit_r) + self.keys[j].view(1, 1, H).to(reps.dtype) * hit_r
        leaf_m, leaf_e, num_operands = place_constant_values(leaf_m, leaf_e, num_text, self.const_m, self.const_e)
        return reps, leaf_m, leaf_e, num_operands


class GatedConstantBank(nn.Module):
    """Fixed-value virtual leaves with a learned per-question presence gate.

    The value is never predicted — that collapses under answer-only supervision. What is
    learned is (a) a binding key per constant, so the pointer can address it, and (b) one
    sigmoid per constant answering "does this question need this number?", read from the
    mean-pooled prompt. The gate scales the slot's value mass, so a closed gate starves any
    program that reads it and the answer gradient teaches both the gate and the pointer.

    Output matches what :meth:`ArithmeticSolver.init_state` expects as ``virtual`` and what
    the recurrent head writes into its virtual slot reps.
    """

    def __init__(self, hidden_size: int, values=DEFAULT_CONSTANTS) -> None:
        super().__init__()
        self.values = tuple(int(v) for v in values)
        m, e = constant_me(self.values)
        self.register_buffer("const_m", m, persistent=False)
        self.register_buffer("const_e", e, persistent=False)
        self.keys = nn.Parameter(torch.randn(len(self.values), hidden_size) * 0.02)
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, len(self.values)))

    def __len__(self) -> int:
        return len(self.values)

    def forward(self, question_hidden: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        B = question_hidden.shape[0]
        C = len(self.values)
        mask = attention_mask.to(question_hidden.dtype).unsqueeze(-1)
        pooled = (question_hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)   # [B,H]
        g = torch.sigmoid(self.gate(pooled))                                    # [B,C]
        return {
            "m": self.const_m.view(1, C, 1).expand(B, C, 1),
            "e": self.const_e.view(1, C, 1).expand(B, C, 1),
            "p": g.unsqueeze(-1),
            "ctx": self.keys.unsqueeze(0).expand(B, C, -1),
            "p_presence": torch.stack([g, 1.0 - g], -1),                        # [B,C,2]
        }


__all__ = ["ConstantLeafBank", "GatedConstantBank", "DEFAULT_CONSTANTS", "constant_me"]
