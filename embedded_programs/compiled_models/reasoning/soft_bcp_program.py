"""
Fully differentiable program bridge for BCP NLI reasoning in GPT-2.

SlotEncoder attends over the residual stream to produce continuous slot embeddings
that are fed directly into SoftBCPEngine, which propagates soft truth values via
temperature-scaled logic operations. No hard symbolic extraction occurs, making the
entire pipeline end-to-end differentiable. Three loss functions supervise the bridge:
decomposed known/polarity losses on the two-headed output, text_answer_loss on the
combined ternary logits, and slot_entropy_loss to encourage peaked slot attention.
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPOutput
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder

GPT2_DIM = 768
LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}


class SoftBCPReasoningProgram(nn.Module):
    """
    Differentiable bridge between GPT-2 hidden states and SoftBCPEngine.

    SlotEncoder extracts continuous slot representations from the residual stream;
    SoftBCPEngine computes probability-weighted ternary logits without hard symbolic
    decisions. The predicted answer index is cached for downstream logit boosting.
    """

    def __init__(self):
        super().__init__()
        self.slot_encoder = SlotEncoder(hidden_dim=GPT2_DIM)
        self.soft_engine = SoftBCPEngine()
        self.register_buffer("logit_boost", torch.tensor(20.0))
        self.phase_number: int = 1
        self.last_answers: dict[int, tuple[int, int]] | None = None
        self.last_soft_logits: torch.Tensor | None = None
        self.last_soft_output: SoftBCPOutput | None = None
        self.last_slot_attn: torch.Tensor | None = None
        self.beta: float = 15.0

    def forward(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        self.last_answers = {}
        self.last_soft_logits = None
        self.last_soft_output = None
        self.last_slot_attn = None
        if context is None:
            return hidden_states
        is_nli = context.get("is_nli")
        if is_nli is None or not bool(is_nli.any().item()):
            return hidden_states
        active = torch.where(is_nli)[0]
        if len(active) == 0:
            return hidden_states

        active_hidden = hidden_states[active]
        active_mask = context["attention_mask"][active]

        bcp_inputs = self.slot_encoder(active_hidden, active_mask)
        self.last_slot_attn = bcp_inputs.slot_attn_weights
        output = self.soft_engine(bcp_inputs, beta=self.beta)
        self.last_soft_logits = output.answer_logits
        self.last_soft_output = output

        pred_indices = output.answer_logits.argmax(dim=-1).tolist()
        for local_idx, batch_idx in enumerate(active.tolist()):
            pred_pos = int(context["prediction_positions"][batch_idx, 0].item())
            answer_idx = pred_indices[local_idx]
            self.last_answers[batch_idx] = (answer_idx, pred_pos)

        return hidden_states

    def _device(self) -> torch.device:
        return self.logit_boost.device

    def soft_answer_loss(self, oracle_answers: dict[int, int]) -> torch.Tensor:
        """
        Decomposed loss between SoftBCPEngine two-headed outputs and oracle labels.

        Known/Unknown loss on all examples; True/False polarity loss only on Known
        examples. No class weights needed — natural balance within each head suffices.
        """
        if self.last_soft_output is None or not oracle_answers:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in oracle_answers:
                indices.append(local_idx)
                targets.append(oracle_answers[batch_idx])
        if not indices:
            return torch.tensor(0.0, device=self._device())
        return self._decomposed_loss(self.last_soft_output, indices, targets)

    def text_answer_loss(self, text_answers: dict[int, int]) -> torch.Tensor:
        """
        Decomposed loss between SoftBCPEngine two-headed outputs and text labels.

        Same decomposed structure as soft_answer_loss but using text-derived labels.
        """
        if self.last_soft_output is None or not text_answers:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in text_answers:
                indices.append(local_idx)
                targets.append(text_answers[batch_idx])
        if not indices:
            return torch.tensor(0.0, device=self._device())
        return self._decomposed_loss(self.last_soft_output, indices, targets)

    def _decomposed_loss(
        self,
        output: SoftBCPOutput,
        indices: list[int],
        targets: list[int],
    ) -> torch.Tensor:
        """
        Two-part loss: Known/Unknown on all examples, True/False only on Known.

        Args:
            output: Full SoftBCPOutput from the engine.
            indices: Local indices into the output tensors for matched examples.
            targets: Target labels (0=True, 1=False, 2=Unknown).
        """
        device = output.known_logits.device

        # Known/Unknown loss on ALL matched examples
        known_targets = torch.tensor(
            [0 if t < 2 else 1 for t in targets], device=device,
        )
        known_logits = output.known_logits[indices]
        known_loss = F.cross_entropy(known_logits, known_targets, label_smoothing=0.05)

        # True/False loss ONLY on Known examples
        known_example_indices = [i for i, t in enumerate(targets) if t < 2]
        if known_example_indices:
            pol_local = [indices[i] for i in known_example_indices]
            pol_logits = output.polarity_logits[pol_local]
            pol_targets = torch.tensor(
                [targets[i] for i in known_example_indices], device=device,
            )
            polarity_loss = F.cross_entropy(pol_logits, pol_targets, label_smoothing=0.05)
        else:
            polarity_loss = torch.tensor(0.0, device=device)

        return known_loss + polarity_loss

    def slot_entropy_loss(self) -> torch.Tensor:
        """
        Entropy regularizer that encourages peaked slot attention distributions.

        Minimizing entropy pushes each slot to attend sharply to one token position,
        promoting discrete-like slot assignments and reducing spurious slot blending.
        """
        if self.last_slot_attn is None:
            return torch.tensor(0.0, device=self._device())
        attn = self.last_slot_attn
        entropy = -(attn * (attn + 1e-8).log()).sum(dim=-1).mean()
        return entropy


class GPT2BlockWithSoftBCP(nn.Module):
    """
    Wraps a GPT-2 transformer block and splices SoftBCPReasoningProgram into its output.

    Context is injected via set_context before each forward pass.
    """

    def __init__(self, block: nn.Module, program: SoftBCPReasoningProgram):
        super().__init__()
        self.block = block
        self.program = program
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program(outputs, self.context)
        hidden = self.program(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])
