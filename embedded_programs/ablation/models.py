"""
Ablation model wrappers: full hybrid architecture with trainable (random) solver
weights instead of analytically compiled ones.

Each class subclasses the corresponding hybrid model and swaps in the ablation
encoder/program. Solver parameters are exposed via solver_parameters() so
training scripts can add them to the optimizer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Arithmetic ablation models
# ---------------------------------------------------------------------------

from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    ArithmeticProgramState,
    ArithmeticEncoder,
    ArithmeticDecoder,
    GPT2BlockWithArithmeticEncoder,
)
from embedded_programs.ablation.arithmetic_ablation import AblationArithmeticEncoder


class AblationArithmeticGPT2(nn.Module):
    """ArithmeticHybridGPT2 with trainable solver replacing compile_and_run."""

    def __init__(self, early_layer: int = 1, late_layer: int = 10):
        super().__init__()
        # Import here to avoid circular imports
        from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2

        # Build the real model then swap the encoder
        self._base = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)

        # Create ablation encoder with same state
        ablation_encoder = AblationArithmeticEncoder(self._base.state)
        # Copy learned weights from original encoder
        ablation_encoder.load_state_dict(self._base.encoder.state_dict(), strict=False)

        # Re-wrap the early layer with ablation encoder
        from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
            GPT2BlockWithArithmeticEncoder,
        )
        original_block = self._base.encoder_wrapper.block
        new_wrapper = GPT2BlockWithArithmeticEncoder(original_block, ablation_encoder)
        self._base.model.transformer.h[early_layer] = new_wrapper
        self._base.encoder_wrapper = new_wrapper
        self._base.encoder = ablation_encoder

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.encoder.trainable_solver.parameters())

    def interface_parameters(self) -> list[nn.Parameter]:
        return self._base.interface_parameters() + self.solver_parameters()

    def base_parameters(self) -> list[nn.Parameter]:
        if hasattr(self._base, 'base_parameters'):
            return self._base.base_parameters()
        interface_ids = {id(p) for p in self.interface_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in interface_ids]

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        return self.interface_parameters(), self.base_parameters()

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationArithmeticLlama(nn.Module):
    """LlamaArithmeticLM with trainable solver replacing compile_and_run."""

    def __init__(self, encoder_layer: int = 4, decoder_layer: int = 15):
        super().__init__()
        from embedded_programs.models.arithmetic.llama_arithmetic_base_model import LlamaArithmeticLM
        from embedded_programs.compiled_models.arithmetic.arithmetic_llama import (
            LlamaArithmeticEncoder,
            LlamaBlockWithArithmeticEncoder,
        )

        self._base = LlamaArithmeticLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)

        # Create ablation encoder (Llama-dim) by subclassing the Llama encoder
        state = self._base.state
        hidden_dim = self._base.model.config.hidden_size
        ablation_encoder = _make_ablation_llama_encoder(state, hidden_dim)
        ablation_encoder.load_state_dict(self._base.encoder.state_dict(), strict=False)

        original_block = self._base.encoder_wrapper.block
        new_wrapper = LlamaBlockWithArithmeticEncoder(original_block, ablation_encoder)
        self._base.model.model.layers[encoder_layer] = new_wrapper
        self._base.encoder_wrapper = new_wrapper
        self._base.encoder = ablation_encoder

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.encoder.trainable_solver.parameters())

    def interface_parameters(self) -> list[nn.Parameter]:
        return self._base.interface_parameters() + self.solver_parameters()

    def base_parameters(self) -> list[nn.Parameter]:
        if hasattr(self._base, 'base_parameters'):
            return self._base.base_parameters()
        interface_ids = {id(p) for p in self.interface_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in interface_ids]

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        return self.interface_parameters(), self.base_parameters()

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationArithmeticQwen(nn.Module):
    """QwenArithmeticLM with trainable solver replacing compile_and_run."""

    def __init__(self, encoder_layer: int = 5, decoder_layer: int = 25):
        super().__init__()
        from embedded_programs.models.arithmetic.qwen_arithmetic_base_model import QwenArithmeticLM
        from embedded_programs.compiled_models.arithmetic.qwen_arithmetic_program import (
            QwenArithmeticEncoder,
            QwenBlockWithArithmeticEncoder,
        )

        self._base = QwenArithmeticLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)

        state = self._base.state
        hidden_dim = self._base.model.config.hidden_size
        ablation_encoder = _make_ablation_qwen_encoder(state, hidden_dim)
        ablation_encoder.load_state_dict(self._base.encoder.state_dict(), strict=False)

        original_block = self._base.encoder_wrapper.block
        new_wrapper = QwenBlockWithArithmeticEncoder(original_block, ablation_encoder)
        self._base.model.model.layers[encoder_layer] = new_wrapper
        self._base.encoder_wrapper = new_wrapper
        self._base.encoder = ablation_encoder

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.encoder.trainable_solver.parameters())

    def interface_parameters(self) -> list[nn.Parameter]:
        return self._base.interface_parameters() + self.solver_parameters()

    def base_parameters(self) -> list[nn.Parameter]:
        if hasattr(self._base, 'base_parameters'):
            return self._base.base_parameters()
        interface_ids = {id(p) for p in self.interface_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in interface_ids]

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        return self.interface_parameters(), self.base_parameters()

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


def _make_ablation_llama_encoder(state, hidden_dim):
    """Create an AblationArithmeticEncoder with Llama-sized layers."""
    from embedded_programs.compiled_models.arithmetic.arithmetic_llama import LlamaArithmeticEncoder
    from embedded_programs.ablation.trainable_solver import TrainableArithmeticSolver

    class _AblationLlamaEncoder(LlamaArithmeticEncoder):
        def __init__(self, state, hidden_dim):
            super().__init__(state, hidden_dim)
            self.trainable_solver = TrainableArithmeticSolver()

        _run_program = AblationArithmeticEncoder._run_program

    return _AblationLlamaEncoder(state, hidden_dim)


def _make_ablation_qwen_encoder(state, hidden_dim):
    """Create an AblationArithmeticEncoder with Qwen-sized layers."""
    from embedded_programs.compiled_models.arithmetic.qwen_arithmetic_program import QwenArithmeticEncoder
    from embedded_programs.ablation.trainable_solver import TrainableArithmeticSolver

    class _AblationQwenEncoder(QwenArithmeticEncoder):
        def __init__(self, state, hidden_dim):
            super().__init__(state, hidden_dim)
            self.trainable_solver = TrainableArithmeticSolver()

        _run_program = AblationArithmeticEncoder._run_program

    return _AblationQwenEncoder(state, hidden_dim)


# ---------------------------------------------------------------------------
# Physics ablation models
# ---------------------------------------------------------------------------

from embedded_programs.ablation.trainable_solver import TrainablePhysicsSolver


class AblationPhysicsGPT2(nn.Module):
    """PhysicsHybridGPT2LM with trainable solver replacing PhysicsProgram.solve()."""

    def __init__(self, encoder_layer: int = 1, decoder_layer: int = 11):
        super().__init__()
        from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM
        self._base = PhysicsHybridGPT2LM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        self.trainable_solver = TrainablePhysicsSolver()
        self._base.encoder.transformer.solve = self.trainable_solver.solve

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_params, llm_params = self._base.trainable_parameter_groups()
        return interface_params + self.solver_parameters(), llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationPhysicsLlama(nn.Module):
    """PhysicsHybridLlamaLM with trainable solver."""

    def __init__(self, encoder_layer: int = 4, decoder_layer: int = 15):
        super().__init__()
        from embedded_programs.models.physics.physics_model_llama import PhysicsHybridLlamaLM
        self._base = PhysicsHybridLlamaLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        self.trainable_solver = TrainablePhysicsSolver()
        self._base.encoder.transformer.solve = self.trainable_solver.solve

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_params, llm_params = self._base.trainable_parameter_groups()
        return interface_params + self.solver_parameters(), llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationPhysicsQwen(nn.Module):
    """PhysicsHybridQwenLM with trainable solver."""

    def __init__(self, encoder_layer: int = 2, decoder_layer: int = 25):
        super().__init__()
        from embedded_programs.models.physics.physics_model_qwen import PhysicsHybridQwenLM
        self._base = PhysicsHybridQwenLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        self.trainable_solver = TrainablePhysicsSolver()
        self._base.encoder.transformer.solve = self.trainable_solver.solve

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_params, llm_params = self._base.trainable_parameter_groups()
        return interface_params + self.solver_parameters(), llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


# ---------------------------------------------------------------------------
# Reasoning ablation models
# ---------------------------------------------------------------------------

from embedded_programs.ablation.reasoning_ablation import AblationHornClauseProgram


class AblationReasoningGPT2(nn.Module):
    """HornClauseHybridGPT2 with trainable solver replacing forward-chaining engines."""

    def __init__(self, extract_layer: int = 4, infer_layer: int = 10):
        super().__init__()
        from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
        self._base = HornClauseHybridGPT2(extract_layer=extract_layer, infer_layer=infer_layer)
        self._swap_engines()

    def _swap_engines(self):
        """Replace the analytical engines with trainable solver."""
        from embedded_programs.constants import GPT2_DIM
        hidden_dim = GPT2_DIM
        old_program = self._base.ep_layer
        new_program = AblationHornClauseProgram(hidden_dim=hidden_dim)
        # Copy FactClassifier weights
        new_program.fact_classifier.load_state_dict(
            old_program.fact_classifier.state_dict(), strict=False
        )
        self._base.ep_layer = new_program
        # Update the wrapper references
        self._base.extract_wrapper.program = new_program
        self._base.infer_wrapper.program = new_program

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.ep_layer.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        if hasattr(self._base, 'trainable_parameter_groups'):
            interface_params, llm_params = self._base.trainable_parameter_groups()
            return interface_params + self.solver_parameters(), llm_params
        # GPT2 reasoning model doesn't have trainable_parameter_groups
        interface_markers = ("ep_layer.", "fact_classifier.", "soft_engine.", "trainable_solver.")
        iface, base = [], []
        solver_ids = {id(p) for p in self.solver_parameters()}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in solver_ids or any(m in name for m in interface_markers):
                iface.append(param)
            else:
                base.append(param)
        return iface, base

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationReasoningLlama(nn.Module):
    """HornClauseHybridLlama with trainable solver."""

    def __init__(self, extract_layer: int = 4, infer_layer: int = 15):
        super().__init__()
        from embedded_programs.models.reasoning.horn_clause_model_llama import HornClauseHybridLlama
        self._base = HornClauseHybridLlama(extract_layer=extract_layer, infer_layer=infer_layer)
        self._swap_engines()

    def _swap_engines(self):
        from embedded_programs.constants import LLAMA_DIM
        old_program = self._base.ep_layer
        new_program = AblationHornClauseProgram(hidden_dim=LLAMA_DIM)
        new_program.fact_classifier.load_state_dict(
            old_program.fact_classifier.state_dict(), strict=False
        )
        self._base.ep_layer = new_program
        self._base.extract_wrapper.program = new_program
        self._base.infer_wrapper.program = new_program

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.ep_layer.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_params, llm_params = self._base.trainable_parameter_groups()
        return interface_params + self.solver_parameters(), llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationReasoningQwen(nn.Module):
    """HornClauseHybridQwen with trainable solver."""

    def __init__(self, extract_layer: int = 12, infer_layer: int = 25):
        super().__init__()
        from embedded_programs.models.reasoning.horn_clause_model_qwen import HornClauseHybridQwen
        self._base = HornClauseHybridQwen(extract_layer=extract_layer, infer_layer=infer_layer)
        self._swap_engines()

    def _swap_engines(self):
        from embedded_programs.constants import QWEN_DIM
        old_program = self._base.ep_layer
        new_program = AblationHornClauseProgram(hidden_dim=QWEN_DIM)
        new_program.fact_classifier.load_state_dict(
            old_program.fact_classifier.state_dict(), strict=False
        )
        self._base.ep_layer = new_program
        self._base.extract_wrapper.program = new_program
        self._base.infer_wrapper.program = new_program

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._base, name)

    def forward(self, batch):
        return self._base.forward(batch)

    def solver_parameters(self) -> list[nn.Parameter]:
        return list(self._base.ep_layer.trainable_solver.parameters())

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_params, llm_params = self._base.trainable_parameter_groups()
        return interface_params + self.solver_parameters(), llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)


class AblationLogicQwen(AblationReasoningQwen):
    """LogicHybridQwen with trainable solver (same architecture, different data)."""
    pass
