"""Horn clause hybrid Llama 3.2-1B model.

Mirrors HornClauseHybridGPT2 but adapted for Llama 3.2-1B (16 layers,
hidden_dim=2048, RoPE). Split-layer extraction: FactClassifier reads
hidden states at layer 4, inference engines + logit boosting at layer 15.

Llama specifics:
    - Backbone: self.model.model  (layers, embed_tokens, norm)
    - No absolute position embedding (uses RoPE)
    - Manual lm_head application after backbone forward
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM

from embedded_programs.constants import LLAMA_MODEL_NAME, LLAMA_DIM
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
    LABELS,
)
from embedded_programs.compiled_models.reasoning.llama_horn_clause_program import (
    LlamaBlockWithFactExtractor,
    LlamaBlockWithHornClause,
)

EXTRACT_LAYER = 4
INFER_LAYER = 15


class BaselineLlamaNLI(nn.Module):
    """Plain Llama 3.2-1B language model with no symbolic components (Phase 1)."""

    def __init__(self):
        super().__init__()
        self.model = LlamaForCausalLM.from_pretrained(
            LLAMA_MODEL_NAME, attn_implementation="sdpa",
        )
        self.model.config.use_cache = False

    def forward(self, batch: dict[str, Any]) -> Any:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        return outputs

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"llama_state_dict": self.model.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["llama_state_dict"])


class HornClauseHybridLlama(nn.Module):
    """Hybrid Llama 3.2-1B with Horn clause reasoning program.

    Split-layer: FactClassifier at extract_layer, inference at infer_layer.
    Structurally identical to HornClauseHybridGPT2 but adapted for
    Llama 3.2-1B (16 layers, 2048 hidden dim, RoPE).
    """

    def __init__(
        self,
        extract_layer: int = EXTRACT_LAYER,
        infer_layer: int = INFER_LAYER,
    ):
        super().__init__()
        self.extract_layer = extract_layer
        self.infer_layer = infer_layer
        self.model = LlamaForCausalLM.from_pretrained(
            LLAMA_MODEL_NAME, attn_implementation="sdpa",
        )
        self.model.config.use_cache = False
        self.ep_layer = FrozenHornClauseProgram(hidden_dim=LLAMA_DIM)

        # Wrap extract layer
        extract_wrapper = LlamaBlockWithFactExtractor(
            self.model.model.layers[extract_layer], self.ep_layer,
        )
        self.model.model.layers[extract_layer] = extract_wrapper
        self.extract_wrapper = extract_wrapper

        # Wrap infer layer
        infer_wrapper = LlamaBlockWithHornClause(
            self.model.model.layers[infer_layer], self.ep_layer, infer_only=True,
        )
        self.model.model.layers[infer_layer] = infer_wrapper
        self.infer_wrapper = infer_wrapper

        self.label_token_ids: dict[str, int] | None = None

    def set_label_tokens(self, label_token_ids: dict[str, int]) -> None:
        self.label_token_ids = label_token_ids

    def forward(self, batch: dict[str, Any]) -> Any:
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

        # Run full model (all layers + final norm + lm_head)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        logits = outputs.logits

        # Logit boost at eval time
        if not self.training and self.ep_layer.last_answers and self.label_token_ids is not None:
            boost = self.ep_layer.logit_boost.to(logits.dtype)
            for batch_idx, (answer_idx, pred_pos) in self.ep_layer.last_answers.items():
                if 0 <= pred_pos < logits.size(1):
                    tid = self.label_token_ids[LABELS[answer_idx]]
                    logits[batch_idx, pred_pos, tid] = (
                        logits[batch_idx, pred_pos, tid] + boost
                    )

        # Compute loss
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(logits=logits, loss=loss)

    def freeze_middle_layers(self) -> None:
        """Freeze pattern for Llama 3.2-1B (16 layers, 0-15):
          embed_tokens:         FROZEN
          Layers 0 to 15:      FROZEN (including extract/infer wrapper blocks)
          norm:                 TRAINED
          lm_head:              TRAINED

        The FactClassifier and inference engine interface params inside the
        wrappers at extract_layer and infer_layer remain trainable — only the
        underlying Llama transformer block weights are frozen.
        """
        self.model.model.embed_tokens.requires_grad_(False)
        for i in range(0, self.infer_layer + 1):
            self.model.model.layers[i].requires_grad_(False)
        # Re-enable interface params inside the wrappers
        self.ep_layer.requires_grad_(True)

    def trainable_parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return (interface_params, llm_params) for differential LR."""
        interface_markers = ("ep_layer.", "fact_classifier.", "soft_engine.")
        interface_ids: set[int] = set()
        interface_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(marker in name for marker in interface_markers):
                interface_params.append(param)
                interface_ids.add(id(param))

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
        missing, unexpected = self.load_state_dict(payload["hybrid_state_dict"], strict=False)
        if missing:
            print(f"  [load_checkpoint] Missing keys (freshly initialized): {missing}")
        if unexpected:
            print(f"  [load_checkpoint] Unexpected keys (ignored): {unexpected}")

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["llama_state_dict"], strict=False)
