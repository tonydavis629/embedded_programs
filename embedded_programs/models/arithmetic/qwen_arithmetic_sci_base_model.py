"""
Two-layer arithmetic_sci Qwen model: encoder at early layer, post-norm decoder at late layer.

QwenArithmeticSciLM wraps a pretrained Qwen3-0.6B and injects a
QwenArithmeticSciEncoder at an early layer and a QwenArithmeticSciDecoder
at a late layer. The encoder reads mantissa+exponent operands and runs the
compiled NumericalProgram; the decoder uses cross-attention to inject digit
information into logit space after RMSNorm.

Mirrors QwenArithmeticLM but uses sci-notation encoder/decoder.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from embedded_programs.compiled_models.arithmetic.qwen_arithmetic_sci_program import (
    ArithmeticSciProgramState,
    QwenArithmeticSciEncoder,
    QwenArithmeticSciDecoder,
    QwenBlockWithArithmeticSciEncoder,
    QwenBlockWithArithmeticSciDecoder,
)
from embedded_programs.compiled_models.arithmetic.arithmetic_sci import SCI_ARITH_OUT_WIDTH
from embedded_programs.constants import QWEN_MODEL_NAME, QWEN_DIM


class QwenArithmeticSciLM(nn.Module):
    """Qwen3-0.6B with arithmetic_sci program split across two transformer layers."""

    def __init__(self, encoder_layer: int = 5, decoder_layer: int = 25):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME, attn_implementation="sdpa"
        )
        self.model.config.use_cache = False
        hidden_dim = self.model.config.hidden_size

        self.state = ArithmeticSciProgramState()
        self.encoder = QwenArithmeticSciEncoder(self.state, hidden_dim)
        self.decoder_module = QwenArithmeticSciDecoder(self.state, hidden_dim)

        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        encoder_wrapper = QwenBlockWithArithmeticSciEncoder(
            self.model.model.layers[encoder_layer], self.encoder
        )
        self.model.model.layers[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        decoder_wrapper = QwenBlockWithArithmeticSciDecoder(
            self.model.model.layers[decoder_layer], self.decoder_module
        )
        self.model.model.layers[decoder_layer] = decoder_wrapper
        self.decoder_wrapper = decoder_wrapper

        self._digit_token_ids: list[int] | None = None
        self._boost_fraction: float = 1.0
        self._boost_rampdown: float = 1.0
        self._confidence_threshold: float = 0.0

        self.model.model.gradient_checkpointing_enable()

    # ── Logit boost ──────────────────────────────────────────────────────
    boost_value: float = 0.0
    digit_token_ids: list[int] | None = None

    def set_boost(self, value: float, digit_token_ids: list[int]) -> None:
        self.boost_value = value
        self.digit_token_ids = digit_token_ids

    def set_digit_token_ids(self, ids: list[int]) -> None:
        self._digit_token_ids = ids

    def set_boost_fraction(self, fraction: float) -> None:
        self._boost_fraction = fraction

    def set_boost_rampdown(self, fraction: float) -> None:
        self._boost_rampdown = fraction

    def set_confidence_threshold(self, threshold: float) -> None:
        self._confidence_threshold = threshold

    confidence_threshold: float = 0.8

    def _apply_logit_boost(self, logits: torch.Tensor) -> torch.Tensor:
        if self.boost_value <= 0 or not self.digit_token_ids or not self.state.decoder_digits:
            return logits
        for bi, pos_digits in self.state.decoder_digits.items():
            if self.state.min_confidence.get(bi, 0.0) < self.confidence_threshold:
                continue
            for pos, digit in pos_digits.items():
                if 0 <= pos < logits.shape[1] and digit < 10:
                    logits[bi, pos, self.digit_token_ids[digit]] += self.boost_value
        return logits

    def build_context(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        is_arith = batch.get(
            "is_arithmetic_sci",
            torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool),
        )
        return {
            "is_arithmetic_sci": is_arith,
            "input_positions": batch.get("input_positions"),
            "input_abacus": batch.get("input_abacus"),
            "prediction_positions": batch.get("prediction_positions"),
            "expression_ops": batch.get("expression_ops"),
            "num_operands": batch.get("num_operands"),
            "num_ops": batch.get("num_ops"),
            "operator_positions": batch.get("operator_positions"),
            "operator_types": batch.get("operator_types"),
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        from types import SimpleNamespace

        self.state.clear()

        context = self.build_context(batch)
        self.encoder_wrapper.set_context(context)
        self.decoder_wrapper.set_context(context)

        transformer_out = self.model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_states = transformer_out[0]

        logits = self.model.lm_head(hidden_states)

        logit_deltas = self.decoder_module.compute_logit_injection(
            self.model.lm_head.weight,
        )
        if logit_deltas is not None:
            coords = self.decoder_module._injection_coords
            for idx, (bi, pos) in enumerate(coords):
                logits[bi, pos] = (
                    logits[bi, pos].float() + logit_deltas[idx]
                ).to(logits.dtype)

        if self.training and self.boost_value > 0:
            logits = self._apply_logit_boost(logits)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(logits=logits, loss=loss)

    def decoder_residual_loss(self, digit_token_ids: list[int]) -> torch.Tensor:
        return self.decoder_module.decoder_residual_loss(
            self.model.model.norm,
            self.model.lm_head.weight,
            digit_token_ids,
        )

    def decoder_supervision_loss(self, digit_token_ids: list[int]) -> torch.Tensor:
        return self.decoder_module.decoder_supervision_loss(
            self.model.lm_head.weight, digit_token_ids,
        )

    def freeze_middle_layers(self) -> None:
        self.model.model.embed_tokens.requires_grad_(False)
        for i in range(0, self.encoder_layer):
            self.model.model.layers[i].requires_grad_(False)
        for i in range(self.encoder_layer + 1, self.decoder_layer):
            self.model.model.layers[i].requires_grad_(False)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    def trainable_parameter_groups(
        self,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        interface_ids: set[int] = set()
        interface_params: list[nn.Parameter] = []
        for p in self.encoder.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))
        for p in self.decoder_module.parameters():
            if p.requires_grad:
                interface_params.append(p)
                interface_ids.add(id(p))

        llm_params = [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in interface_ids
        ]
        return interface_params, llm_params

    def interface_parameters(self) -> list[nn.Parameter]:
        params = []
        params.extend(self.encoder.parameters())
        params.extend(self.decoder_module.parameters())
        return params

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["qwen_state_dict"], strict=False)
