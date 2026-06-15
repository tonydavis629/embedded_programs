"""
Program bridge for Horn-clause NLI reasoning embedded in GPT-2.

FactClassifier reads hidden states at known entity/predicate positions to produce
SoftBCPInputs; SoftBCPEngine provides training gradients while HardMatrixEngine
provides exact inference answers.

Supports split-layer operation: FactClassifier runs at an early layer (e.g. 4)
for stronger lexical signal, while the inference engines and logit boosting run
at a late layer (e.g. 10).

GPT-2-specific block wrappers.
"""
from typing import Any

import torch
import torch.nn as nn

from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
    GPT2_DIM,
    LABELS,
    LABEL_TO_INDEX,
)


class GPT2BlockWithFactExtractor(nn.Module):
    """Wraps a GPT-2 block and runs FactClassifier extraction on its output (early layer)."""

    def __init__(self, block: nn.Module, program: FrozenHornClauseProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program.extract(outputs, self.context)
        hidden = self.program.extract(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])


class GPT2BlockWithHornClause(nn.Module):
    """
    Wraps a GPT-2 transformer block and runs inference on its output (late layer).

    In split-layer mode, extraction already happened at an earlier layer.
    In single-layer mode, does both extract + infer.
    """

    def __init__(self, block: nn.Module, program: FrozenHornClauseProgram, infer_only: bool = False):
        super().__init__()
        self.block = block
        self.program = program
        self.infer_only = infer_only
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if self.infer_only:
            fn = self.program.infer
        else:
            fn = self.program.forward
        if isinstance(outputs, torch.Tensor):
            return fn(outputs, self.context)
        hidden = fn(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])
