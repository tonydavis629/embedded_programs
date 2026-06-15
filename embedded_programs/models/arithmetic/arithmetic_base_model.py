"""
Hybrid GPT-2 model for arithmetic expression evaluation.

ArithmeticHybridGPT2 wraps a pretrained GPT-2 and injects an ArithmeticEncoder
at an early transformer layer and an ArithmeticDecoder at a late layer. The
encoder reads operand digits from early hidden states and runs the symbolic
solver; the decoder injects result digits into late hidden states. After the
full forward pass, logits at result token positions are boosted by a learned
scalar so the language model generates the correct digit characters.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.constants import DEFAULT_LAYER_INDEX
from embedded_programs.data.arithmetic import OUT_WIDTH
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    ArithmeticProgramState,
    ArithmeticEncoder,
    ArithmeticDecoder,
    GPT2BlockWithArithmeticEncoder,
    GPT2BlockWithArithmeticDecoder,
)


class ArithmeticHybridGPT2(nn.Module):
    """GPT-2 with an arithmetic symbolic program split across two transformer layers.

    ArithmeticEncoder hooks into an early layer (strong lexical signal) to detect
    expression structure and read operand digits. ArithmeticDecoder hooks into a
    late layer (strong semantic signal) to inject computed result digits. Both
    share state through ArithmeticProgramState.
    """

    def __init__(self, early_layer: int = 1, late_layer: int = 10):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.state = ArithmeticProgramState()
        self.encoder = ArithmeticEncoder(self.state)
        self.decoder_module = ArithmeticDecoder(self.state)

        self.early_layer = early_layer
        self.late_layer = late_layer

        # Wrap early layer with encoder
        encoder_wrapper = GPT2BlockWithArithmeticEncoder(
            self.model.transformer.h[early_layer],
            self.encoder,
        )
        self.model.transformer.h[early_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        # Wrap late layer with decoder
        decoder_wrapper = GPT2BlockWithArithmeticDecoder(
            self.model.transformer.h[late_layer],
            self.decoder_module,
        )
        self.model.transformer.h[late_layer] = decoder_wrapper
        self.decoder_wrapper = decoder_wrapper

        self._digit_token_ids: list[int] | None = None
        self._boost_fraction: float = 1.0
        self._boost_rampdown: float = 1.0  # 1.0 = full boost, 0.0 = no boost
        self._confidence_threshold: float = 0.0

    def set_digit_token_ids(self, ids: list[int]) -> None:
        self._digit_token_ids = ids

    def set_boost_fraction(self, fraction: float) -> None:
        self._boost_fraction = fraction

    def set_boost_rampdown(self, fraction: float) -> None:
        """fraction: 1.0 = full boost, 0.0 = no boost"""
        self._boost_rampdown = fraction

    def set_confidence_threshold(self, threshold: float) -> None:
        self._confidence_threshold = threshold

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        # Clear shared state before each forward pass
        self.state.clear()

        is_arith = batch.get(
            "is_general_arithmetic",
            torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool),
        )
        context = {
            "program_mask": batch.get(
                "program_mask", torch.zeros_like(batch["input_ids"])
            ),
            "input_positions": batch.get("input_positions"),
            "input_abacus": batch.get("input_abacus"),
            "prediction_positions": batch.get("prediction_positions"),
            "is_general_arithmetic": is_arith,
            "expression_ops": batch.get("expression_ops"),
            "num_operands": batch.get("num_operands"),
            "num_ops": batch.get("num_ops"),
            "operator_positions": batch.get("operator_positions"),
            "operator_types": batch.get("operator_types"),
            "result_abacus": batch.get("result_abacus"),
        }
        self.encoder_wrapper.set_context(context)
        self.decoder_wrapper.set_context(context)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        # Logit boost: only apply during training as a supplement to decoder injection.
        if self.training and self.state.decoder_digits:
            effective_boost = self.decoder_module.logit_boost * self._boost_fraction * self._boost_rampdown
            rpos = batch.get("result_boost_positions")
            rtid = batch.get("result_boost_token_ids")
            if rpos is not None and rtid is not None:
                for bi in self.state.decoder_digits.keys():
                    min_conf = self.state.min_confidence.get(bi, 0.0)
                    if min_conf < self._confidence_threshold:
                        continue
                    for i in range(rpos.size(1)):
                        pos = int(rpos[bi, i].item())
                        tid = int(rtid[bi, i].item())
                        seq_len = outputs.logits.size(1)
                        if 0 <= pos < seq_len and tid >= 0:
                            outputs.logits[bi, pos, tid] = (
                                outputs.logits[bi, pos, tid]
                                + effective_boost.to(outputs.logits.dtype)
                            )
            elif self._digit_token_ids is not None:
                seq_len = outputs.logits.size(1)
                for bi, pd in self.state.decoder_digits.items():
                    min_conf = self.state.min_confidence.get(bi, 0.0)
                    if min_conf < self._confidence_threshold:
                        continue
                    for pos, digit in pd.items():
                        if pos < seq_len:
                            tid = self._digit_token_ids[digit]
                            outputs.logits[bi, pos, tid] = (
                                outputs.logits[bi, pos, tid]
                                + effective_boost.to(outputs.logits.dtype)
                            )

        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def interface_parameters(self) -> list[nn.Parameter]:
        params = []
        params.extend(self.encoder.parameters())
        params.extend(self.decoder_module.parameters())
        return params

    def base_parameters(self) -> list[nn.Parameter]:
        interface_ids = {id(p) for p in self.interface_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in interface_ids]
