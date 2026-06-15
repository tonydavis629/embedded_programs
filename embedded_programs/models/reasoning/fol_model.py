"""First-order logic hybrid GPT-2 model.

Wraps GPT-2 with a FrozenFOLProgram injected at layer 6. SlotEncoder extracts
structured inputs from the residual stream. Answer space is binary (Yes/No).
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.reasoning.fol_program import (
    FrozenFOLProgram,
    GPT2BlockWithFOL,
)

LAYER_INDEX = 6


class FOLHybridGPT2(nn.Module):
    """Hybrid GPT-2 with a first-order logic program at layer 6."""

    def __init__(self, layer_index: int = LAYER_INDEX):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = FrozenFOLProgram()
        self.layer_index = layer_index
        wrapped = GPT2BlockWithFOL(self.model.transformer.h[layer_index], self.ep_layer)
        self.model.transformer.h[layer_index] = wrapped
        self.wrapper = wrapped
        self._yes_token: int | None = None
        self._no_token: int | None = None

    def set_answer_tokens(self, yes_token: int, no_token: int) -> None:
        self._yes_token = yes_token
        self._no_token = no_token

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        is_fol = batch.get("is_fol", torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool))
        context: dict[str, Any] = {
            "program_mask": batch.get("program_mask", torch.zeros_like(batch["input_ids"])),
            "prediction_position": batch.get("prediction_position"),
            "query_entity_id": batch.get("query_entity_id"),
            "query_pred_id": batch.get("query_pred_id"),
            "is_fol": is_fol,
            "attention_mask": batch["attention_mask"],
        }
        if "_binary_facts" in batch:
            context["_binary_facts"] = batch["_binary_facts"]
        self.ep_layer._last_is_fol = is_fol

        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        if self.ep_layer.last_answers and self._yes_token is not None:
            boost = self.ep_layer.logit_boost
            for bi, (answer, pred_pos) in self.ep_layer.last_answers.items():
                target_token = self._yes_token if answer == 1 else self._no_token
                outputs.logits[bi, pred_pos, target_token] = (
                    outputs.logits[bi, pred_pos, target_token] + boost.to(outputs.logits.dtype)
                )

        logits = outputs.logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(logits=logits, loss=loss)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)
