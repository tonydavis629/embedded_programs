"""
GPT-2-based models for the Physics domain.

PhysicsHybridGPT2LM places the encoder at layer 1 (reads hidden states,
runs detectors + solver) and the decoder after ln_f (writes solver-informed
residuals into post-ln_f hidden states before lm_head). The whole GPT-2
trains end-to-end on normal CE.

Loss components (phases 2–3):
    L_main = L_ce (all trainable params)
    L_interface = L_router + L_input_role + L_output_role + L_encoder + L_dec_residual + L_focus + L_dec_supervision (interface params only)
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.data.physics import OUT_WIDTH
from embedded_programs.compiled_models.physics.gpt2_physics_program import (
    FrozenPhysicsProgram,
    SolverDecoder,
    GPT2BlockWithEncoder,
    FrozenPhysicsSciProgram,
    SolverSciDecoder,
    GPT2BlockWithSciEncoder,
    SCI_OUT_WIDTH,
)

ENCODER_LAYER = 1
DECODER_LAYER = 11


class PhysicsHybridGPT2LM(nn.Module):
    """Hybrid GPT-2 with encoder at layer 1 and decoder after ln_f.

    The encoder (FrozenPhysicsProgram) reads hidden states after layer 1,
    runs detectors and the solver, and stores results in a shared solver_state.
    The decoder (SolverDecoder) adds residuals to post-ln_f hidden states
    before lm_head, giving a clean gradient path with no LayerNorm dampening.
    """

    def __init__(self, encoder_layer: int = ENCODER_LAYER, decoder_layer: int = DECODER_LAYER):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.encoder = FrozenPhysicsProgram()
        self.solver_decoder = SolverDecoder()
        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        # Shared state between encoder and decoder
        self.solver_state: dict[str, Any] = {}

        # Wrap layer 1 with encoder
        encoder_wrapper = GPT2BlockWithEncoder(
            self.model.transformer.h[encoder_layer], self.encoder
        )
        self.model.transformer.h[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        # decoder_layer kept as attribute for freeze_middle_layers range
        # SolverDecoder is called directly in forward() after ln_f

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

        # Pass ground truth prediction_positions for the decoder during training
        # (the learned output role net may not yet detect positions accurately)
        if batch.get("prediction_positions") is not None:
            self.solver_state["gt_prediction_positions"] = batch["prediction_positions"]

        self.encoder_wrapper.set_context(context, self.solver_state)

        # Run transformer (layers 0-11 + ln_f) — encoder fires at layer 1
        transformer_out = self.model.transformer(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_states = transformer_out[0]  # (B, T, D) — post-ln_f

        # Inject decoder residuals AFTER ln_f, before lm_head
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
        """Direct CE: decoder residual → full-vocab lm_head (no LayerNorm, no base hidden).

        Scores the decoder's residual output alone against full vocabulary,
        following arithmetic's pattern. Gradient flows through scale * mlp(inp).
        """
        residual_map = self.solver_state.get("decoder_residuals")
        solver_digits = self.solver_state.get("solver_digits")
        prediction_positions = self.solver_state.get(
            "gt_prediction_positions", self.solver_state.get("prediction_positions"))
        if not residual_map or not solver_digits or prediction_positions is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        lm_head_w = self.model.lm_head.weight.detach()  # (vocab, D) — full vocab, detached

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
                residual = residual_map[key]  # scale * mlp(inp) — live gradient
                vocab_logits = residual.float() @ lm_head_w.float().T  # (vocab_size,)
                logits_list.append(vocab_logits)
                targets.append(digit_token_ids[digit])  # token ID in vocab space

        if not logits_list:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return F.cross_entropy(torch.stack(logits_list),
                               torch.tensor(targets, device=logits_list[0].device))

    def decoder_residual_loss(self, digit_token_ids: list[int],
                              eligible_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Stop-gradient residual supervision.

        For each prediction position: detach base hidden state (post-ln_f), add
        decoder residual, project through lm_head digit rows, CE loss against
        correct digit. No ln_f needed — base_hidden is already normalized.
        Gradient flows ONLY through the residual → decoder parameters.
        """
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
                # Stop-grad on base, gradient flows only through residual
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
        """Freeze pattern (encoder=1, decoder after ln_f, GPT-2 has layers 0-11):
          wte, wpe:    FROZEN
          Layer 0:     FROZEN
          Layer 1:     TRAINED (encoder wrapper)
          Layers 2-10: FROZEN
          Layer 11:    TRAINED (plain block, decoder injects after ln_f)
          ln_f:        TRAINED
          lm_head:     TRAINED
        """
        self.model.transformer.wte.requires_grad_(False)
        self.model.transformer.wpe.requires_grad_(False)
        for i in range(0, self.encoder_layer):
            self.model.transformer.h[i].requires_grad_(False)
        for i in range(self.encoder_layer + 1, self.decoder_layer):
            self.model.transformer.h[i].requires_grad_(False)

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
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)


class PhysicsSciHybridGPT2LM(nn.Module):
    """Hybrid GPT-2 with sci-format encoder/decoder.

    Same architecture as PhysicsHybridGPT2LM but uses:
    - FrozenPhysicsSciProgram encoder (wider roles for mantissa+exponent)
    - SolverSciDecoder decoder (writes mantissa, sign, and exponent digits)
    """

    def __init__(self, encoder_layer: int = ENCODER_LAYER, decoder_layer: int = DECODER_LAYER):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.encoder = FrozenPhysicsSciProgram()
        self.solver_decoder = SolverSciDecoder()
        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        self.solver_state: dict[str, Any] = {}

        encoder_wrapper = GPT2BlockWithSciEncoder(
            self.model.transformer.h[encoder_layer], self.encoder
        )
        self.model.transformer.h[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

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
                "program_mask": batch.get("program_mask", torch.zeros_like(batch["input_ids"])),
                "input_positions": batch.get("input_positions"),
                "input_abacus": batch.get("input_abacus"),
                "prediction_positions": batch.get("prediction_positions"),
                "equation_type": batch.get("equation_type"),
            })

        self.solver_state = {}

        if batch.get("prediction_positions") is not None:
            self.solver_state["gt_prediction_positions"] = batch["prediction_positions"]

        self.encoder_wrapper.set_context(context, self.solver_state)

        transformer_out = self.model.transformer(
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
                # Map digit to token ID; sign position uses digit 0/1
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
                targets.append(min(digit, 9))

        if not h_list:
            return torch.tensor(0.0, device=device)

        h_stack = torch.stack(h_list)
        logits = h_stack.float() @ digit_w.float().T
        target_tensor = torch.tensor(targets, device=device)
        return F.cross_entropy(logits, target_tensor)

    def freeze_middle_layers(self) -> None:
        self.model.transformer.wte.requires_grad_(False)
        self.model.transformer.wpe.requires_grad_(False)
        for i in range(0, self.encoder_layer):
            self.model.transformer.h[i].requires_grad_(False)
        for i in range(self.encoder_layer + 1, self.decoder_layer):
            self.model.transformer.h[i].requires_grad_(False)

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
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)
