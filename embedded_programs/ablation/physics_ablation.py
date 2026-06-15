"""
Ablation subclass for physics: replaces PhysicsProgram.solve() with
TrainablePhysicsSolver.solve() inside FrozenPhysicsProgram.
"""
from typing import Any

import torch

from embedded_programs.compiled_models.physics.physics import EQ_INPUT_MAP
from embedded_programs.ablation.trainable_solver import TrainablePhysicsSolver


def _make_ablation_physics_program(base_cls):
    """Factory: create an ablation subclass of a FrozenPhysicsProgram variant.

    Works for both gpt2_physics_program.FrozenPhysicsProgram and
    qwen_physics_program.FrozenPhysicsProgram (they share the same
    self.transformer.solve() call pattern).
    """

    class AblationPhysicsProgram(base_cls):
        """FrozenPhysicsProgram with analytical solver replaced by trainable solver."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Replace the analytical PhysicsProgram with a trainable one
            self.trainable_solver = TrainablePhysicsSolver()
            # Monkey-patch self.transformer.solve to use trainable solver
            self.transformer.solve = self.trainable_solver.solve

    return AblationPhysicsProgram


# Create concrete classes for import convenience.
# These are lazily instantiated because the base classes have heavy imports.

def get_gpt2_ablation_physics_program():
    from embedded_programs.compiled_models.physics.gpt2_physics_program import (
        FrozenPhysicsProgram as GPT2FrozenPhysicsProgram,
    )
    return _make_ablation_physics_program(GPT2FrozenPhysicsProgram)


def get_qwen_ablation_physics_program():
    from embedded_programs.compiled_models.physics.qwen_physics_program import (
        FrozenPhysicsProgram as QwenFrozenPhysicsProgram,
    )
    return _make_ablation_physics_program(QwenFrozenPhysicsProgram)
