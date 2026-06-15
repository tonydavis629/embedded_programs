"""Horn clause hybrid Qwen3-0.6B model.

Mirrors HornClauseHybridGPT2 but adapted for Qwen3-0.6B (28 layers,
hidden_dim=1024, RoPE). Split-layer extraction: FactClassifier reads
hidden states at layer 6, inference engines + logit boosting at layer 22.

Qwen specifics:
    - Backbone: self.model.model  (layers, embed_tokens, norm)
    - No absolute position embedding (uses RoPE)
    - Gradient checkpointing enabled for memory
    - Manual lm_head application after backbone forward
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from embedded_programs.constants import QWEN_MODEL_NAME, QWEN_DIM
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram,
    LABELS,
)
from embedded_programs.compiled_models.reasoning.qwen_horn_clause_program import (
    QwenBlockWithFactExtractor,
    QwenBlockWithHornClause,
)

EXTRACT_LAYER = 12
INFER_LAYER = 25


class BaselineQwenNLI(nn.Module):
    """Plain Qwen3-0.6B language model with no symbolic components (Phase 1)."""

    def __init__(self):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME, attn_implementation="sdpa",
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
        torch.save({"qwen_state_dict": self.model.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["qwen_state_dict"])


class HornClauseHybridQwen(nn.Module):
    """Hybrid Qwen3-0.6B with Horn clause reasoning program.

    Split-layer: FactClassifier at extract_layer, inference at infer_layer.
    Structurally identical to HornClauseHybridGPT2 but adapted for
    Qwen3-0.6B (28 layers, 1024 hidden dim, RoPE).
    """

    def __init__(
        self,
        extract_layer: int = EXTRACT_LAYER,
        infer_layer: int = INFER_LAYER,
    ):
        super().__init__()
        self.extract_layer = extract_layer
        self.infer_layer = infer_layer
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_NAME, attn_implementation="sdpa",
        )
        self.model.config.use_cache = False
        self.ep_layer = FrozenHornClauseProgram(hidden_dim=QWEN_DIM)

        # Wrap extract layer
        extract_wrapper = QwenBlockWithFactExtractor(
            self.model.model.layers[extract_layer], self.ep_layer,
        )
        self.model.model.layers[extract_layer] = extract_wrapper
        self.extract_wrapper = extract_wrapper

        # Wrap infer layer
        infer_wrapper = QwenBlockWithHornClause(
            self.model.model.layers[infer_layer], self.ep_layer, infer_only=True,
        )
        self.model.model.layers[infer_layer] = infer_wrapper
        self.infer_wrapper = infer_wrapper

        self.label_token_ids: dict[str, int] | None = None

        # Enable gradient checkpointing for memory efficiency
        self.model.model.gradient_checkpointing_enable()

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

        # Run backbone (all layers + final norm)
        transformer_out = self.model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_states = transformer_out[0]  # (B, T, D) post-norm

        # Apply lm_head manually
        logits = self.model.lm_head(hidden_states)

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
        """Freeze pattern for Qwen3-0.6B (28 layers, 0-27):
          embed_tokens:         FROZEN
          Layers 0 to 25:      FROZEN (including extract/infer wrapper blocks)
          Layers 26-27:        TRAINED
          norm:                 TRAINED
          lm_head:              TRAINED

        The FactClassifier and inference engine interface params inside the
        wrappers at extract_layer and infer_layer remain trainable — only the
        underlying Qwen transformer block weights are frozen.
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
        self.model.load_state_dict(payload["qwen_state_dict"], strict=False)
