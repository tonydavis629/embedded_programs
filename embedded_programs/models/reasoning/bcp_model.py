"""Boolean constraint propagation hybrid GPT-2 model.

Wraps GPT-2 with an NLIReasoningProgram (BCP-based) injected at layer 6.
SlotEncoder extracts structured inputs from the residual stream; logit boosting
is probability-weighted across all answer labels.
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.reasoning.bcp_program import (
    NLIReasoningProgram,
    GPT2BlockWithBCP,
    LABELS,
)

LAYER_INDEX = 6


class BCPHybridGPT2(nn.Module):
    """Hybrid GPT-2 with a BCP reasoning program at layer 6."""

    def __init__(self, layer_index: int = LAYER_INDEX):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = NLIReasoningProgram()
        wrapped = GPT2BlockWithBCP(self.model.transformer.h[layer_index], self.ep_layer)
        self.model.transformer.h[layer_index] = wrapped
        self.wrapper = wrapped
        self.label_token_ids: dict[str, int] | None = None

    def set_label_tokens(self, label_token_ids: dict[str, int]) -> None:
        self.label_token_ids = label_token_ids

    def forward(self, batch: dict[str, Any]):
        context = {
            "prediction_positions": batch["prediction_positions"],
            "is_nli": batch["is_nli"],
            "attention_mask": batch["attention_mask"],
            "_problems": batch.get("_problems", {}),
        }
        self.ep_layer._last_is_nli = batch["is_nli"]
        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        if self.ep_layer.last_soft_logits is not None and self.label_token_ids is not None:
            is_nli = batch["is_nli"]
            active = torch.where(is_nli)[0]
            if len(active) > 0:
                answer_probs = F.softmax(self.ep_layer.last_soft_logits, dim=-1)
                boost = self.ep_layer.logit_boost.to(outputs.logits.dtype)
                for local_idx, batch_idx in enumerate(active.tolist()):
                    pred_pos = int(batch["prediction_positions"][batch_idx, 0].item())
                    if 0 <= pred_pos < outputs.logits.size(1):
                        for label_idx, label in enumerate(LABELS):
                            tid = self.label_token_ids[label]
                            outputs.logits[batch_idx, pred_pos, tid] = (
                                outputs.logits[batch_idx, pred_pos, tid]
                                + boost * answer_probs[local_idx, label_idx]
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
