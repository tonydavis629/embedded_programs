"""
Two-layer arithmetic Llama model: encoder at early layer, post-norm decoder at late layer.

LlamaArithmeticLM wraps a pretrained Llama and injects a LlamaArithmeticEncoder
at an early transformer layer and a LlamaArithmeticDecoder at a late layer.  The
encoder reads operand digits from early hidden states and runs the symbolic engine;
the decoder uses cross-attention to inject per-position digit information into
logit space after RMSNorm.

The middle layers (between encoder and decoder) are frozen so the LLM learns to
present operands at the encoder layer AND consume results at the decoder layer
through its own attention mechanism.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM

from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    ArithmeticProgramState,
)
from embedded_programs.compiled_models.arithmetic.arithmetic_llama import (
    LlamaArithmeticDecoder,
    LlamaArithmeticEncoder,
    LlamaBlockWithArithmeticDecoder,
    LlamaBlockWithArithmeticEncoder,
)
from embedded_programs.constants import LLAMA_MODEL_NAME


class LlamaArithmeticLM(nn.Module):
    """Llama with arithmetic program split across two transformer layers.

    LlamaArithmeticEncoder hooks into an early layer (strong lexical signal) to
    detect expression structure and read operand digits.  LlamaArithmeticDecoder
    hooks into a late layer (strong semantic signal) to inject computed result
    digits via post-norm logit-space injection.  Both share state through
    ArithmeticProgramState.
    """

    def __init__(self, encoder_layer: int = 4, decoder_layer: int = 15):
        super().__init__()
        self.model = LlamaForCausalLM.from_pretrained(
            LLAMA_MODEL_NAME, attn_implementation="sdpa"
        )
        self.model.config.use_cache = False
        hidden_dim = self.model.config.hidden_size

        self.state = ArithmeticProgramState()
        self.encoder = LlamaArithmeticEncoder(self.state, hidden_dim)
        self.decoder_module = LlamaArithmeticDecoder(self.state, hidden_dim)

        self.encoder_layer = encoder_layer
        self.decoder_layer = decoder_layer

        # Wrap encoder layer
        encoder_wrapper = LlamaBlockWithArithmeticEncoder(
            self.model.model.layers[encoder_layer], self.encoder
        )
        self.model.model.layers[encoder_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        # Wrap decoder layer
        decoder_wrapper = LlamaBlockWithArithmeticDecoder(
            self.model.model.layers[decoder_layer], self.decoder_module
        )
        self.model.model.layers[decoder_layer] = decoder_wrapper
        self.decoder_wrapper = decoder_wrapper

        self._digit_token_ids: list[int] | None = None
        self._boost_fraction: float = 1.0
        self._boost_rampdown: float = 1.0
        self._confidence_threshold: float = 0.0

    # ── Logit boost ──────────────────────────────────────────────────────
    boost_value: float = 0.0
    digit_token_ids: list[int] | None = None

    def set_boost(self, value: float, digit_token_ids: list[int]) -> None:
        """Set logit boost strength (0 = off, 20 = full scaffold)."""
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
        """Add boost_value to correct digit logits at prediction positions.

        Gated by encoder confidence: suppressed when min_confidence < threshold
        to avoid amplifying wrong program outputs from an uncertain classifier.
        """
        if self.boost_value <= 0 or not self.digit_token_ids or not self.state.decoder_digits:
            return logits
        for bi, pos_digits in self.state.decoder_digits.items():
            if self.state.min_confidence.get(bi, 0.0) < self.confidence_threshold:
                continue
            for pos, digit in pos_digits.items():
                if 0 <= pos < logits.shape[1]:
                    logits[bi, pos, self.digit_token_ids[digit]] += self.boost_value
        return logits

    def build_context(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        is_arith = batch.get(
            "is_general_arithmetic",
            torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool),
        )
        return {
            "is_general_arithmetic": is_arith,
            "input_positions": batch.get("input_positions"),
            "input_abacus": batch.get("input_abacus"),
            "prediction_positions": batch.get("prediction_positions"),
            "expression_ops": batch.get("expression_ops"),
            "num_operands": batch.get("num_operands"),
            "num_ops": batch.get("num_ops"),
            "operator_positions": batch.get("operator_positions"),
            "operator_types": batch.get("operator_types"),
            "result_abacus": batch.get("result_abacus"),
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        self.state.clear()

        context = self.build_context(batch)
        self.encoder_wrapper.set_context(context)
        self.decoder_wrapper.set_context(context)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context -- gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        # Post-norm logit injection
        logit_deltas = self.decoder_module.compute_logit_injection(
            self.model.lm_head.weight,
        )
        if logit_deltas is not None:
            coords = self.decoder_module._injection_coords
            for idx, (bi, pos) in enumerate(coords):
                outputs.logits[bi, pos] = (
                    outputs.logits[bi, pos].float() + logit_deltas[idx]
                ).to(outputs.logits.dtype)

        # Apply logit boost before loss computation (training scaffold)
        if self.training and self.boost_value > 0:
            outputs.logits = self._apply_logit_boost(outputs.logits)

        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def decoder_residual_loss(
        self, digit_token_ids: list[int],
    ) -> torch.Tensor:
        """Stop-gradient residual supervision routed through ln_f and lm_head."""
        return self.decoder_module.decoder_residual_loss(
            self.model.model.norm,
            self.model.lm_head.weight,
            digit_token_ids,
        )

    def decoder_supervision_loss(
        self, digit_token_ids: list[int],
    ) -> torch.Tensor:
        """Direct decoder supervision through full vocab (lm_head detached)."""
        return self.decoder_module.decoder_supervision_loss(
            self.model.lm_head.weight, digit_token_ids,
        )

    def freeze_middle_layers(self) -> None:
        """Freeze layers before encoder, between encoder and decoder, plus embed_tokens.

        Freeze pattern (for encoder_layer=4, decoder_layer=15):
          Layers 0-3:  FROZEN  (pretrained abstraction)
          Layer 4:     TRAINED (encoder wrapper)
          Layers 5-14: FROZEN  (pretrained)
          Layer 15:    TRAINED (decoder wrapper)
          lm_head:     TRAINED
          model.norm:  TRAINED
          embed_tokens: FROZEN
        """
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
        """Return (interface_params, llm_params) for differential LR.

        interface_params: encoder + decoder module parameters
        llm_params: trainable LLM layers (encoder-block, decoder-block, lm_head, etc.)
        """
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
