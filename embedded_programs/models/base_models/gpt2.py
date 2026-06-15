"""
Base GPT-2 model classes for hybrid embedded-program architectures.

Provides the generic block wrapper, baseline model, and hybrid base class.
Task-specific models subclass ``HybridGPT2LM`` and override ``build_context``
to extract the right keys from the training batch.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.constants import DEFAULT_LAYER_INDEX


class GPT2BlockWithProgram(nn.Module):
    """Wraps a GPT-2 transformer block and appends an embedded-program call.

    After the wrapped block processes its inputs normally, the embedded program
    reads the resulting hidden states and runs its solver.  Context (operand
    positions, masks, etc.) is injected per-forward via ``set_context``.
    """

    def __init__(self, block: nn.Module, embedded_program: nn.Module):
        super().__init__()
        self.block = block
        self.embedded_program = embedded_program
        self.context: dict[str, torch.Tensor] | None = None

    def set_context(self, context: dict[str, torch.Tensor] | None) -> None:
        self.context = context

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.embedded_program(outputs, self.context)
        hidden_states = self.embedded_program(outputs[0], self.context)
        return (hidden_states,) + tuple(outputs[1:])


class BaselineGPT2LM(nn.Module):
    """Plain GPT-2 language model with no symbolic components (Phase 1)."""

    def __init__(self):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False

    def forward(self, batch: dict[str, Any]) -> Any:
        return self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gpt2_state_dict": self.model.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"])


class HybridGPT2LM(nn.Module):
    """Base hybrid GPT-2 model with an embedded program spliced into one layer.

    Subclasses must override ``build_context`` to extract program-specific
    context from the training batch.  The program instance is passed in at
    construction time so this class is agnostic to the specific solver.
    """

    def __init__(self, program: nn.Module, layer_index: int = DEFAULT_LAYER_INDEX):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = program
        self.layer_index = layer_index
        wrapped = GPT2BlockWithProgram(
            self.model.transformer.h[layer_index], self.ep_layer,
        )
        self.model.transformer.h[layer_index] = wrapped
        self.wrapper = wrapped

    def build_context(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the context dict that the embedded program needs."""
        raise NotImplementedError

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        context = self.build_context(batch)
        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context here — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.
        # Context is overwritten on the next forward call anyway.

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
