"""
Word arithmetic model: wraps ArithmeticHybridGPT2 with a GPT2OperationClassifier.

The GPT2OperationClassifier infers the arithmetic operation from natural language
context in word problems. It hooks into ArithmeticEncoder to supply the
operation when the ExpressionDetector finds digits but no operator tokens.

The classifier reads from a deeper transformer layer (default: 6) for richer
semantic signal, while the expression detector stays at the early layer (4).
"""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from embedded_programs.constants import GPT2_DIM
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.compiled_models.arithmetic.gpt2_operation_classifier import (
    GPT2OperationClassifier,
    gpt2_operation_classification_loss,
)


class ArithmeticModel(nn.Module):
    """ArithmeticHybridGPT2 extended with a GPT2OperationClassifier for word problems."""

    def __init__(self, base_model: ArithmeticHybridGPT2, classifier_layer: int = 6):
        super().__init__()
        self.base = base_model
        self.classifier_layer = classifier_layer
        self.operation_classifier = GPT2OperationClassifier(GPT2_DIM)

        # Register forward hook on the classifier layer to capture hidden states
        target_block = self.base.model.transformer.h[classifier_layer]
        target_block.register_forward_hook(self._capture_classifier_hidden)

    def _capture_classifier_hidden(self, module, input, output):
        """Forward hook to capture hidden states from the classifier layer."""
        hidden = output[0] if isinstance(output, tuple) else output
        self.base.state.classifier_hidden_states = hidden.detach()

    def _classify_operation(
        self, sample_hidden: torch.Tensor, role_logits: torch.Tensor,
        *, bi: int = 0, n_ops_needed: int = 1,
    ) -> list[int]:
        """Hook called by ArithmeticEncoder when detector finds digits but no operators.

        At inference time this is called from the encoder at the early layer,
        before the classifier layer has executed.  We run a partial forward
        pass through the intermediate layers to obtain deeper representations.

        Args:
            sample_hidden: (1, T, hidden_dim) -- single sample hidden states
            role_logits: (1, T, NUM_ROLES) -- from ExpressionDetector
            bi: batch index of the current sample
            n_ops_needed: number of operator slots to predict
        Returns:
            list of predicted op_codes
        """
        from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_DIGIT

        # Run through layers (early_layer+1) to classifier_layer to get deeper representations
        deeper = sample_hidden
        for idx in range(self.base.early_layer + 1, self.classifier_layer + 1):
            layer = self.base.model.transformer.h[idx]
            out = layer(deeper)
            deeper = out[0] if isinstance(out, tuple) else out

        # Build non-digit mask from layer-4 role predictions (detector trained there)
        pred_roles = role_logits.argmax(-1)  # (1, T)
        attn = getattr(self, '_cached_attn_mask', None)
        if attn is not None:
            T = deeper.shape[1]
            sample_attn = attn[bi:bi + 1, :T].bool()
            non_digit_mask = (pred_roles != ROLE_DIGIT) & sample_attn
        else:
            non_digit_mask = pred_roles != ROLE_DIGIT  # (1, T)

        # Route single-op through single-op head, multi-op through per-slot head
        if n_ops_needed == 1:
            logits = self.operation_classifier(deeper.detach(), non_digit_mask, multi_op=False)
            return [int(logits[0].argmax(-1).item())]
        else:
            logits = self.operation_classifier(deeper.detach(), non_digit_mask, multi_op=True)
            preds = logits[0, :n_ops_needed].argmax(-1)
            return preds.tolist()

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        # Cache attention mask for the op classifier hook
        self._cached_attn_mask = batch.get("attention_mask")
        # Set the hook so the encoder can fall back to op classification
        self.base.encoder._op_classifier_hook = self._classify_operation
        outputs = self.base(batch)
        self.base.encoder._op_classifier_hook = None
        self._cached_attn_mask = None
        return outputs

    def op_classifier_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute operation classification loss using layer-6 hidden states for
        the classifier and layer-4 hidden states for role detection."""
        hidden = self.base.state.classifier_hidden_states  # layer 6
        early_hidden = self.base.state.early_hidden_states  # layer 4
        if hidden is None or early_hidden is None:
            device = next(self.operation_classifier.parameters()).device
            return torch.tensor(0.0, device=device)

        # Get role logits from expression detector (trained at early layer)
        with torch.no_grad():
            role_logits, _, _ = self.base.encoder.expression_detector(early_hidden)

        return gpt2_operation_classification_loss(
            self.operation_classifier, hidden, role_logits, batch,
        )

    def interface_parameters(self) -> list[nn.Parameter]:
        """All trainable interface parameters (base + operation classifier)."""
        return list(self.base.interface_parameters()) + list(self.operation_classifier.parameters())

    # Delegate common methods to base
    def set_digit_token_ids(self, ids: list[int]) -> None:
        self.base.set_digit_token_ids(ids)

    def set_boost_fraction(self, fraction: float) -> None:
        self.base.set_boost_fraction(fraction)

    def set_boost_rampdown(self, fraction: float) -> None:
        self.base.set_boost_rampdown(fraction)

    def set_confidence_threshold(self, threshold: float) -> None:
        self.base.set_confidence_threshold(threshold)

    @property
    def state(self):
        return self.base.state

    @property
    def encoder(self):
        return self.base.encoder

    @property
    def decoder_module(self):
        return self.base.decoder_module

    @property
    def model(self):
        return self.base.model

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        sd = payload["hybrid_state_dict"]
        # Remap base-model checkpoint keys if needed (e.g. saved by
        # ArithmeticHybridGPT2 without the `base.` prefix)
        model_keys = set(self.state_dict().keys())
        if not any(k in model_keys for k in sd):
            remapped = {f"base.{k}": v for k, v in sd.items()}
            if any(k in model_keys for k in remapped):
                sd = remapped
        self.load_state_dict(sd, strict=False)
