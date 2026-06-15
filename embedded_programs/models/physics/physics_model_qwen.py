"""
Qwen3-0.6B-based models for the Physics domain.

Mirrors PhysicsHybridGPT2LM: encoder at layer 2 (read-only), decoder after
final norm (writes solver-informed residuals before lm_head).  Same 3-phase
curriculum, same loss components.

Qwen3-0.6B specifics:
    - 28 layers, hidden_dim=1024
    - Backbone: self.model.model  (layers, embed_tokens, norm)
    - No absolute position embedding (uses RoPE)
    - Gradient checkpointing enabled for memory
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from embedded_programs.constants import QWEN_MODEL_NAME, QWEN_DIM
from embedded_programs.compiled_models.physics.physics import OUT_WIDTH, SCI_OUT_WIDTH
from embedded_programs.compiled_models.physics.qwen_physics_program import (
    FrozenPhysicsProgram,
    SolverDecoder,
    FrozenPhysicsSciProgram,
    SolverSciDecoder,
)

ENCODER_LAYER = 2
DECODER_LAYER = 25


class QwenBlockWithEncoder(nn.Module):
    """Wraps a Qwen decoder layer. Runs the encoder after the block."""

    def __init__(self, block: nn.Module, program: FrozenPhysicsProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None
        self.solver_state: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        """Proxy unknown attributes (e.g. attention_type) to the wrapped block."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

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


class BaselineQwenLM(nn.Module):
    """Plain Qwen3-0.6B language model with no symbolic components (Phase 1)."""

    def __init__(self):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL_NAME, attn_implementation="sdpa")
        self.model.config.use_cache = False

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        return self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"qwen_state_dict": self.model.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["qwen_state_dict"])


class PhysicsHybridQwenLM(nn.Module):
    """Hybrid Qwen3-0.6B with encoder at layer 2 and decoder after final norm.

    Structurally identical to PhysicsHybridGPT2LM but adapted for
    Qwen3-0.6B (28 layers, 1024 hidden dim, RoPE).
    """

    def __init__(self, encoder_layer: int = ENCODER_LAYER, decoder_layer: int = DECODER_LAYER):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL_NAME, attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.encoder = FrozenPhysicsProgram(hidden_dim=QWEN_DIM)
        self.solver_decoder = SolverDecoder(hidden_dim=QWEN_DIM)
        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        # Shared state between encoder and decoder
        self.solver_state: dict[str, Any] = {}

        # Wrap encoder layer
        encoder_wrapper = QwenBlockWithEncoder(
            self.model.model.layers[encoder_layer], self.encoder
        )
        self.model.model.layers[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        # Enable gradient checkpointing for memory efficiency
        self.model.model.gradient_checkpointing_enable()

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        from types import SimpleNamespace

        is_phys = batch.get(
            "is_physics", torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool)
        )

        context: dict[str, Any] = {
            "is_physics": is_phys,
            "attention_mask": batch.get("attention_mask"),
        }

        # Always pass ground truth metadata when available (for dual-read supervision)
        if batch.get("input_positions") is not None:
            context.update({
                "program_mask": batch.get(
                    "program_mask", torch.zeros_like(batch["input_ids"])
                ),
                "input_positions": batch.get("input_positions"),
                "input_abacus": batch.get("input_abacus"),
                "prediction_positions": batch.get("prediction_positions"),
                "equation_type": batch.get("equation_type"),
            })

        # Reset shared solver state
        self.solver_state = {}

        if batch.get("prediction_positions") is not None:
            self.solver_state["gt_prediction_positions"] = batch["prediction_positions"]

        self.encoder_wrapper.set_context(context, self.solver_state)

        # Run backbone (all layers + final norm) — encoder fires at encoder_layer
        transformer_out = self.model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_states = transformer_out[0]  # (B, T, D) — post-norm

        # Inject decoder residuals AFTER final norm, before lm_head
        if self.solver_state.get("solver_digits"):
            hidden_states = self.solver_decoder(hidden_states, self.solver_state)

        # Apply lm_head manually
        logits = self.model.lm_head(hidden_states)

        # Plain CE loss
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(logits=logits, loss=loss)

    def decoder_supervision_loss(self, digit_token_ids: list[int],
                              eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Direct CE: decoder residual → full-vocab lm_head (no LayerNorm, no base hidden)."""
        residual_map = self.solver_state.get("decoder_residuals")
        solver_digits = self.solver_state.get("solver_digits")
        prediction_positions = self.solver_state.get(
            "gt_prediction_positions", self.solver_state.get("prediction_positions"))
        if not residual_map or not solver_digits or prediction_positions is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        lm_head_w = self.model.lm_head.weight.detach()  # (vocab, D)

        logits_list, targets = [], []
        for bi, digits in solver_digits.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for i, digit in enumerate(digits):
                if i >= OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                key = (bi, pos)
                if key not in residual_map:
                    continue
                residual = residual_map[key]
                vocab_logits = residual.float() @ lm_head_w.float().T
                logits_list.append(vocab_logits)
                targets.append(digit_token_ids[digit])

        if not logits_list:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return F.cross_entropy(torch.stack(logits_list),
                               torch.tensor(targets, device=logits_list[0].device))

    def decoder_residual_loss(self, digit_token_ids: list[int],
                              eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Stop-gradient residual supervision."""
        device = self.encoder.digit_classifier[0].weight.device
        residual_map = self.solver_state.get("decoder_residuals")
        solver_digits = self.solver_state.get("solver_digits")
        base_hidden = self.solver_state.get("decoder_base_hidden")
        prediction_positions = self.solver_state.get(
            "gt_prediction_positions", self.solver_state.get("prediction_positions"))

        if not residual_map or not solver_digits or base_hidden is None or prediction_positions is None:
            return torch.tensor(0.0, device=device)

        digit_ids_tensor = torch.tensor(digit_token_ids, device=device)
        digit_w = self.model.lm_head.weight[digit_ids_tensor]  # (10, D)

        h_list: list[torch.Tensor] = []
        targets: list[int] = []

        for bi, digits in solver_digits.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for i, digit in enumerate(digits):
                if i >= OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                if pos < 0 or pos >= base_hidden.shape[1]:
                    continue
                key = (bi, pos)
                if key not in residual_map:
                    continue
                h_modified = base_hidden[bi, pos].detach() + residual_map[key]
                h_list.append(h_modified)
                targets.append(digit)

        if not h_list:
            return torch.tensor(0.0, device=device)

        h_stack = torch.stack(h_list)  # (N, D)
        logits = h_stack.float() @ digit_w.float().T  # (N, 10)
        target_tensor = torch.tensor(targets, device=device)
        return F.cross_entropy(logits, target_tensor)

    def freeze_middle_layers(self) -> None:
        """Freeze pattern (encoder=2, decoder after norm, Qwen3-0.6B has layers 0-27):
          embed_tokens:    FROZEN
          Layers 0-1:      FROZEN
          Layer 2:          TRAINED (encoder wrapper)
          Layers 3-24:     FROZEN
          Layer 25:        TRAINED
          Layers 26-27:    TRAINED
          norm:            TRAINED
          lm_head:         TRAINED
        """
        self.model.model.embed_tokens.requires_grad_(False)
        for i in range(0, self.encoder_layer):
            self.model.model.layers[i].requires_grad_(False)
        for i in range(self.encoder_layer + 1, self.decoder_layer):
            self.model.model.layers[i].requires_grad_(False)

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return (interface_params, llm_params) for differential LR."""
        interface_ids: set[int] = set()
        interface_params: list[nn.Parameter] = []
        for p in self.encoder.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))
        for p in self.solver_decoder.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))

        llm_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in interface_ids
        ]
        return interface_params, llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["qwen_state_dict"], strict=False)


# ===========================================================================
# Sci-format (mantissa+exponent) Qwen hybrid model
# ===========================================================================


class QwenBlockWithSciEncoder(nn.Module):
    """Wraps a Qwen decoder layer. Runs the sci encoder after the block."""

    def __init__(self, block: nn.Module, program: FrozenPhysicsSciProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None
        self.solver_state: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        """Proxy unknown attributes (e.g. attention_type) to the wrapped block."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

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


class PhysicsSciHybridQwenLM(nn.Module):
    """Hybrid Qwen3-0.6B with sci-format encoder/decoder.

    Same architecture as PhysicsHybridQwenLM but uses:
    - FrozenPhysicsSciProgram encoder (wider roles for mantissa+exponent)
    - SolverSciDecoder decoder (writes mantissa, sign, and exponent digits)
    """

    def __init__(self, encoder_layer: int = ENCODER_LAYER, decoder_layer: int = DECODER_LAYER):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL_NAME, attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.encoder = FrozenPhysicsSciProgram(hidden_dim=QWEN_DIM)
        self.solver_decoder = SolverSciDecoder(hidden_dim=QWEN_DIM)
        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        self.solver_state: dict[str, Any] = {}

        encoder_wrapper = QwenBlockWithSciEncoder(
            self.model.model.layers[encoder_layer], self.encoder
        )
        self.model.model.layers[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        self.model.model.gradient_checkpointing_enable()

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        from types import SimpleNamespace

        is_phys = batch.get(
            "is_physics", torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool)
        )

        context: dict[str, Any] = {
            "is_physics": is_phys,
            "attention_mask": batch.get("attention_mask"),
        }

        if batch.get("input_positions") is not None:
            context.update({
                "program_mask": batch.get(
                    "program_mask", torch.zeros_like(batch["input_ids"])
                ),
                "input_positions": batch.get("input_positions"),
                "input_abacus": batch.get("input_abacus"),
                "prediction_positions": batch.get("prediction_positions"),
                "equation_type": batch.get("equation_type"),
            })

        self.solver_state = {}

        if batch.get("prediction_positions") is not None:
            self.solver_state["gt_prediction_positions"] = batch["prediction_positions"]

        self.encoder_wrapper.set_context(context, self.solver_state)

        transformer_out = self.model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_states = transformer_out[0]

        if self.solver_state.get("solver_digits"):
            hidden_states = self.solver_decoder(hidden_states, self.solver_state)

        logits = self.model.lm_head(hidden_states)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(logits=logits, loss=loss)

    def decoder_supervision_loss(self, digit_token_ids: list[int],
                              eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        residual_map = self.solver_state.get("decoder_residuals")
        solver_digits = self.solver_state.get("solver_digits")
        prediction_positions = self.solver_state.get(
            "gt_prediction_positions", self.solver_state.get("prediction_positions"))
        if not residual_map or not solver_digits or prediction_positions is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        lm_head_w = self.model.lm_head.weight.detach()

        logits_list, targets = [], []
        for bi, digits in solver_digits.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for i, digit in enumerate(digits):
                if i >= SCI_OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                key = (bi, pos)
                if key not in residual_map:
                    continue
                residual = residual_map[key]
                vocab_logits = residual.float() @ lm_head_w.float().T
                logits_list.append(vocab_logits)
                targets.append(digit_token_ids[min(digit, 9)])

        if not logits_list:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return F.cross_entropy(torch.stack(logits_list),
                               torch.tensor(targets, device=logits_list[0].device))

    def decoder_residual_loss(self, digit_token_ids: list[int],
                              eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        device = self.encoder.digit_classifier[0].weight.device
        residual_map = self.solver_state.get("decoder_residuals")
        solver_digits = self.solver_state.get("solver_digits")
        base_hidden = self.solver_state.get("decoder_base_hidden")
        prediction_positions = self.solver_state.get(
            "gt_prediction_positions", self.solver_state.get("prediction_positions"))

        if not residual_map or not solver_digits or base_hidden is None or prediction_positions is None:
            return torch.tensor(0.0, device=device)

        digit_ids_tensor = torch.tensor(digit_token_ids, device=device)
        digit_w = self.model.lm_head.weight[digit_ids_tensor]

        h_list: list[torch.Tensor] = []
        targets: list[int] = []

        for bi, digits in solver_digits.items():
            if eligible_mask is not None and not eligible_mask[bi]:
                continue
            for i, digit in enumerate(digits):
                if i >= SCI_OUT_WIDTH:
                    break
                pos = int(prediction_positions[bi, i].item())
                if pos < 0 or pos >= base_hidden.shape[1]:
                    continue
                key = (bi, pos)
                if key not in residual_map:
                    continue
                h_modified = base_hidden[bi, pos].detach() + residual_map[key]
                h_list.append(h_modified)
                targets.append(digit)

        if not h_list:
            return torch.tensor(0.0, device=device)

        h_stack = torch.stack(h_list)
        logits = h_stack.float() @ digit_w.float().T
        target_tensor = torch.tensor(targets, device=device)
        return F.cross_entropy(logits, target_tensor)

    def freeze_middle_layers(self) -> None:
        """Same freeze pattern as PhysicsHybridQwenLM."""
        self.model.model.embed_tokens.requires_grad_(False)
        for i in range(0, self.encoder_layer):
            self.model.model.layers[i].requires_grad_(False)
        for i in range(self.encoder_layer + 1, self.decoder_layer):
            self.model.model.layers[i].requires_grad_(False)

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_ids: set[int] = set()
        interface_params: list[nn.Parameter] = []
        for p in self.encoder.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))
        for p in self.solver_decoder.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))

        llm_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in interface_ids
        ]
        return interface_params, llm_params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["qwen_state_dict"], strict=False)
