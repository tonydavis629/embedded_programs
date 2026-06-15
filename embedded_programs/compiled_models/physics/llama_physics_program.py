"""
Bridge between Llama hidden states and the Physics symbolic solver.

Reuses FrozenPhysicsProgram and SolverDecoder from qwen_physics_program.py,
instantiated with hidden_dim=2048 for Llama 3.2-1B. Only the block wrappers
are Llama-specific (no __getattr__ proxy needed).
"""
from typing import Any

import torch
import torch.nn as nn

from embedded_programs.compiled_models.physics.qwen_physics_program import (
    FrozenPhysicsProgram,
    SolverDecoder,
)
from embedded_programs.constants import LLAMA_DIM


class LlamaBlockWithPhysicsEncoder(nn.Module):
    """Wraps a Llama decoder layer. Runs the physics encoder after the block."""

    def __init__(self, block: nn.Module, program: FrozenPhysicsProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None
        self.solver_state: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None, solver_state: dict[str, Any] | None = None) -> None:
        self.context = ctx
        self.solver_state = solver_state

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            self.program(outputs, self.context, self.solver_state)
            return outputs
        self.program(outputs[0], self.context, self.solver_state)
        return outputs


class LlamaBlockWithPhysicsDecoder(nn.Module):
    """Wraps a Llama decoder layer. Runs the physics decoder after the block."""

    def __init__(self, block: nn.Module, decoder: SolverDecoder):
        super().__init__()
        self.block = block
        self.decoder = decoder
        self.solver_state: dict[str, Any] | None = None

    def set_solver_state(self, solver_state: dict[str, Any] | None) -> None:
        self.solver_state = solver_state

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            if self.solver_state and self.solver_state.get("solver_digits"):
                return self.decoder(outputs, self.solver_state)
            return outputs
        hidden = outputs[0]
        if self.solver_state and self.solver_state.get("solver_digits"):
            hidden = self.decoder(hidden, self.solver_state)
        return (hidden,) + tuple(outputs[1:])
