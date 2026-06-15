"""
Base Llama model classes for hybrid embedded-program architectures.

Provides the generic block wrapper, baseline model, and hybrid base class.
Task-specific models subclass ``HybridLlamaLM`` and override ``build_context``
to extract the right keys from the training batch.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM

from embedded_programs.constants import DEFAULT_LLAMA_LAYER_INDEX, LLAMA_DIM, LLAMA_MODEL_NAME


class LlamaBlockWithProgram(nn.Module):
    """Wraps a Llama transformer block and appends an embedded-program call.

    When ``broadcast=True``, calls ``embedded_program.forward_broadcast()`` which
    adds the program output to all positions.  Otherwise calls the default
    ``forward()`` which leaves hidden states unmodified for logit-boost consumers.
    """

    def __init__(self, block: nn.Module, embedded_program: nn.Module, broadcast: bool = False):
        super().__init__()
        self.block = block
        self.embedded_program = embedded_program
        self.broadcast = broadcast
        self.context: dict[str, torch.Tensor] | None = None

    def set_context(self, context: dict[str, torch.Tensor] | None) -> None:
        self.context = context

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        hidden = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
        if self.broadcast:
            hidden = self.embedded_program.forward_broadcast(hidden, self.context)
        else:
            hidden = self.embedded_program(hidden, self.context)
        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])


class BaselineLlamaLM(nn.Module):
    """Plain Llama language model with no symbolic components (Phase 1)."""

    def __init__(self):
        super().__init__()
        self.model = LlamaForCausalLM.from_pretrained(LLAMA_MODEL_NAME, attn_implementation="sdpa")
        self.model.config.use_cache = False

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        return self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )

    def save_checkpoint(self, path: Path) -> None:
        torch.save({"llama_state_dict": self.model.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["llama_state_dict"])


class HybridLlamaLM(nn.Module):
    """Base hybrid Llama model with an embedded program spliced into one layer.

    Subclasses must override ``build_context`` to extract program-specific
    context from the training batch.
    """

    def __init__(self, program: nn.Module, layer_index: int = DEFAULT_LLAMA_LAYER_INDEX, broadcast: bool = False):
        super().__init__()
        self.model = LlamaForCausalLM.from_pretrained(LLAMA_MODEL_NAME, attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.ep_layer = program
        self.layer_index = layer_index
        wrapped = LlamaBlockWithProgram(
            self.model.model.layers[layer_index], self.ep_layer, broadcast=broadcast,
        )
        self.model.model.layers[layer_index] = wrapped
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
        self.model.load_state_dict(payload["llama_state_dict"], strict=False)

    def save_checkpoint(self, path: Path) -> None:
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])
