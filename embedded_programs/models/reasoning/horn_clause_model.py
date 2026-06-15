"""Horn clause hybrid GPT-2 model.

Wraps GPT-2 with a FrozenHornClauseProgram using split-layer extraction:
FactClassifier reads hidden states at an early layer (default 4) for stronger
lexical signal, while inference engines and logit boosting run at a late layer
(default 10).
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
    LABELS,
)
from embedded_programs.compiled_models.reasoning.gpt2_horn_clause_program import (
    GPT2BlockWithFactExtractor,
    GPT2BlockWithHornClause,
)

EXTRACT_LAYER = 4
INFER_LAYER = 10


class HornClauseHybridGPT2(nn.Module):
    """Hybrid GPT-2 with a Horn clause reasoning program.

    Split-layer: FactClassifier at extract_layer, inference at infer_layer.
    """

    def __init__(self, extract_layer: int = EXTRACT_LAYER, infer_layer: int = INFER_LAYER):
        super().__init__()
        self.extract_layer = extract_layer
        self.infer_layer = infer_layer
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = FrozenHornClauseProgram()

        # Wrap early layer: extraction only
        extract_wrapper = GPT2BlockWithFactExtractor(
            self.model.transformer.h[extract_layer], self.ep_layer,
        )
        self.model.transformer.h[extract_layer] = extract_wrapper
        self.extract_wrapper = extract_wrapper

        # Wrap late layer: inference only
        infer_wrapper = GPT2BlockWithHornClause(
            self.model.transformer.h[infer_layer], self.ep_layer, infer_only=True,
        )
        self.model.transformer.h[infer_layer] = infer_wrapper
        self.infer_wrapper = infer_wrapper

        self.label_token_ids: dict[str, int] | None = None

    def set_label_tokens(self, label_token_ids: dict[str, int]) -> None:
        self.label_token_ids = label_token_ids

    def forward(self, batch: dict[str, Any]):
        context = {
            "prediction_positions": batch["prediction_positions"],
            "is_nli": batch["is_nli"],
            "attention_mask": batch["attention_mask"],
            "_problems": batch.get("_problems", {}),
            "_entity_positions": batch.get("_entity_positions", {}),
            "_predicate_positions": batch.get("_predicate_positions", {}),
        }
        self.ep_layer._last_is_nli = batch["is_nli"]
        self.extract_wrapper.set_context(context)
        self.infer_wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        if not self.training and self.ep_layer.last_answers and self.label_token_ids is not None:
            boost = self.ep_layer.logit_boost.to(outputs.logits.dtype)
            for batch_idx, (answer_idx, pred_pos) in self.ep_layer.last_answers.items():
                if 0 <= pred_pos < outputs.logits.size(1):
                    tid = self.label_token_ids[LABELS[answer_idx]]
                    outputs.logits[batch_idx, pred_pos, tid] = (
                        outputs.logits[batch_idx, pred_pos, tid] + boost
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

    def freeze_middle_layers(self) -> None:
        """Freeze all GPT-2 layers except the extract and infer layers, ln_f, and lm_head.

        wte, wpe:              FROZEN
        Extract layer:         TRAINED (hosts FactClassifier)
        Infer layer:           TRAINED (hosts inference engines)
        All other layers:      FROZEN
        ln_f:                  TRAINED
        lm_head:               TRAINED
        """
        self.model.transformer.wte.requires_grad_(False)
        self.model.transformer.wpe.requires_grad_(False)
        for i, block in enumerate(self.model.transformer.h):
            if i not in (self.extract_layer, self.infer_layer):
                block.requires_grad_(False)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        missing, unexpected = self.load_state_dict(payload["hybrid_state_dict"], strict=False)
        if missing:
            print(f"  [load_checkpoint] Missing keys (freshly initialized): {missing}")
        if unexpected:
            print(f"  [load_checkpoint] Unexpected keys (ignored): {unexpected}")

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)
