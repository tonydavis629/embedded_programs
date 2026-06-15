"""
GPT-2 models for the kinematics domain.

KinematicsHybridGPT2 splices FrozenKinematicsProgram into GPT-2 at layer 6,
giving the language model access to an exact symbolic solver mid-forward-pass.
For the Phase 1 baseline, use ``BaselineGPT2LM`` from ``models.baseline``.
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.data.kinematics import OUT_WIDTH
from embedded_programs.compiled_models.kinematics.kinematics_program import (
    FrozenKinematicsProgram,
    GPT2BlockWithKinematicsProgram,
)

LAYER_INDEX = 6


class KinematicsHybridGPT2(nn.Module):
    """Hybrid GPT-2 with a frozen kinematics solver spliced at a configurable layer.

    The GPT-2 transformer block at layer_index is replaced by
    GPT2BlockWithKinematicsProgram, which runs the original attention/MLP block
    then hands its hidden states to FrozenKinematicsProgram. After the forward
    pass the model applies logit boosts to predicted digit token positions and
    computes next-token cross-entropy loss.
    """

    def __init__(self, layer_index: int = LAYER_INDEX):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = FrozenKinematicsProgram()
        self.layer_index = layer_index
        wrapped = GPT2BlockWithKinematicsProgram(
            self.model.transformer.h[layer_index], self.ep_layer
        )
        self.model.transformer.h[layer_index] = wrapped
        self.wrapper = wrapped
        self._digit_token_ids: list[int] | None = None

    def set_digit_token_ids(self, ids: list[int]) -> None:
        self._digit_token_ids = ids

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        context = {
            "program_mask": batch.get(
                "program_mask", torch.zeros_like(batch["input_ids"])
            ),
            "input_positions": batch.get("input_positions"),
            "input_abacus": batch.get("input_abacus"),
            "prediction_positions": batch.get("prediction_positions"),
            "equation_type": batch.get("equation_type"),
        }
        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        if self.ep_layer.last_decoder_digits:
            boost = self.ep_layer.logit_boost
            result_boost_positions = batch.get("result_boost_positions")
            result_boost_token_ids = batch.get("result_boost_token_ids")
            if (
                result_boost_positions is not None
                and result_boost_token_ids is not None
            ):
                for bi in self.ep_layer.last_decoder_digits.keys():
                    for i in range(result_boost_positions.size(1)):
                        pos = int(result_boost_positions[bi, i].item())
                        tid = int(result_boost_token_ids[bi, i].item())
                        if pos >= 0 and tid >= 0:
                            outputs.logits[bi, pos, tid] = outputs.logits[
                                bi, pos, tid
                            ] + boost.to(outputs.logits.dtype)
            elif self._digit_token_ids is not None:
                for bi, pd in self.ep_layer.last_decoder_digits.items():
                    for pos, digit in pd.items():
                        tid = self._digit_token_ids[digit]
                        outputs.logits[bi, pos, tid] = outputs.logits[
                            bi, pos, tid
                        ] + boost.to(outputs.logits.dtype)

        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)


