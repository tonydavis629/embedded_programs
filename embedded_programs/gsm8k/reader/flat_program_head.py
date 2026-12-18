"""Flat program head: one label per whole program (the reach control).

The typed head decides each step's operator and operand pointers separately, so it can
emit programs it never saw. This head emits a distribution over a fixed inventory of whole
programs and retains the program index throughout execution. Its reach is the inventory:
a program outside it gets zero mass. It is the language-model
counterpart of the flat 108-way head in the MNIST circuit testbed.

Inventory entries are in row-relative slot space: a leaf pointer is a text-number index,
a scratch pointer is ``-(k + 1)`` for "the value written by step k", resolved per row as
``num_operands + k`` (the executor's scratch slots start after the row's leaves).
"""
from __future__ import annotations

import torch
from torch import nn

from embedded_programs.gsm8k.program.program_distribution import ProgramDistribution, ProgramInventory


class FlatProgramMixture(ProgramInventory):
    def __init__(self, inventory: list[list[list[int]]], d: int, *, n_ops: int, max_ops: int,
                 n_slots: int) -> None:
        super().__init__(inventory, max_ops=max_ops)
        C = len(inventory)
        self.n_ops, self.max_ops, self.n_slots = int(n_ops), int(max_ops), int(n_slots)
        # hidden width d, not max(d, C): the inventory can hold tens of thousands of labels
        self.cls = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, C))

    def forward(self, s: torch.Tensor, num_operands: torch.Tensor):
        """``s[B,T,d]`` -> a joint program law; invalid programs retain explicit failure mass."""
        logits = self.cls(s.mean(1))
        valid = num_operands.to(s.device)[:, None] > self.max_leaf[None]
        masked = logits.masked_fill(~valid, -torch.inf)
        # If the whole inventory is inapplicable, retain its explicit failure law.
        # Otherwise exclude missing-input programs before normalization/sampling.
        logp = torch.log_softmax(torch.where(valid.any(-1, keepdim=True), masked, logits), -1)
        nop = num_operands.to(s.device)
        programs = super().forward(nop)
        return ProgramDistribution(logp, programs)


def abstract_program(program: list[list[int]], num_operands: int) -> tuple | None:
    """Fiber-cache program (row-relative slots) -> hashable inventory entry, or None if malformed."""
    out = []
    for t, (o, l, r, w) in enumerate(program):
        if w != num_operands + t:
            return None
        refs = tuple(x if x < num_operands else -(x - num_operands + 1) for x in (l, r))
        if any(x >= num_operands + t for x in (l, r)):
            return None
        out.append((int(o),) + refs)
    return tuple(out)
