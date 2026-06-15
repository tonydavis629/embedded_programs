"""
Program bridge for Boolean Constraint Propagation (BCP) NLI reasoning in GPT-2.

SlotEncoder attends over the full residual stream to produce SoftBCPInputs;
SoftBCPEngine provides training gradients while HardMatrixEngine provides
exact inference answers.
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPOutput
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder

GPT2_DIM = 768
LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}


class NLIReasoningProgram(nn.Module):
    """
    Bridges GPT-2 hidden states and BCP reasoning via SlotEncoder extraction.

    SlotEncoder extracts structured inputs from the full residual stream;
    SoftBCPEngine runs differentiable forward chaining for training;
    HardMatrixEngine discretizes and solves for inference answers.
    """

    def __init__(self):
        super().__init__()
        self.slot_encoder = SlotEncoder(hidden_dim=GPT2_DIM)
        self.soft_engine = SoftBCPEngine()
        self.hard_engine = HardMatrixEngine()
        self.register_buffer("logit_boost", torch.tensor(20.0))
        self.beta: float = 15.0

        self.last_answers: dict[int, tuple[int, int]] | None = None
        self.last_soft_logits: torch.Tensor | None = None
        self.last_soft_output: SoftBCPOutput | None = None
        self.last_slot_attn: torch.Tensor | None = None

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

        # Soft path (for training loss)
        output = self.soft_engine(bcp_inputs, beta=self.beta)
        self.last_soft_logits = output.answer_logits
        self.last_soft_output = output

        # Hard path (for answer + logit boost)
        hard_tt = (bcp_inputs.truth_table.detach() > 0.5).float().cpu().numpy()
        hard_W_rule = (bcp_inputs.W_rule.detach() > 0.5).float().cpu().numpy()
        hard_W_cons = (bcp_inputs.W_cons.detach() > 0.5).float().cpu().numpy()
        hard_thresholds = bcp_inputs.thresholds.detach().cpu().numpy()
        q_ent = bcp_inputs.query_entity.detach().argmax(dim=-1).cpu().tolist()
        q_pred = bcp_inputs.query_pred.detach().argmax(dim=-1).cpu().tolist()

        for local_idx, batch_idx in enumerate(active.tolist()):
            answer = self.hard_engine.solve(
                hard_tt[local_idx], hard_W_rule[local_idx], hard_W_cons[local_idx],
                hard_thresholds[local_idx], q_ent[local_idx], q_pred[local_idx],
            )
            pred_pos = int(context["prediction_positions"][batch_idx, 0].item())
            self.last_answers[batch_idx] = (answer, pred_pos)

        return hidden_states

    def _device(self) -> torch.device:
        return self.logit_boost.device

    def soft_answer_loss(self, oracle_answers: dict[int, int]) -> torch.Tensor:
        """
        Decomposed loss between SoftBCPEngine two-headed outputs and oracle labels.

        Known/Unknown loss on all examples; True/False polarity loss only on Known
        examples.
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

    def _decomposed_loss(
        self,
        output: SoftBCPOutput,
        indices: list[int],
        targets: list[int],
    ) -> torch.Tensor:
        device = output.known_logits.device
        known_targets = torch.tensor(
            [0 if t < 2 else 1 for t in targets], device=device,
        )
        known_logits = output.known_logits[indices]
        known_loss = F.cross_entropy(known_logits, known_targets, label_smoothing=0.05)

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

    def text_answer_loss(self, text_answers: dict[int, int]) -> torch.Tensor:
        """Decomposed loss using text-derived labels instead of oracle labels."""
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

    def slot_attention_loss(self, entity_positions: dict[int, list[int]]) -> torch.Tensor:
        """Supervise entity slot attention toward known entity token positions."""
        if self.last_slot_attn is None:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()

        total_loss = torch.tensor(0.0, device=self._device())
        count = 0
        for local_idx, batch_idx in enumerate(active):
            if batch_idx not in entity_positions:
                continue
            positions = entity_positions[batch_idx]
            attn = self.last_slot_attn[local_idx]  # (n_slots, seq_len)
            for slot_idx, pos in enumerate(positions):
                if pos < 0 or slot_idx >= attn.shape[0] or pos >= attn.shape[1]:
                    continue
                total_loss = total_loss + (1.0 - attn[slot_idx, pos])
                count += 1
        return total_loss / max(count, 1)

    def slot_entropy_loss(self) -> torch.Tensor:
        """Entropy regularizer that encourages peaked slot attention distributions."""
        if self.last_slot_attn is None:
            return torch.tensor(0.0, device=self._device())
        attn = self.last_slot_attn
        entropy = -(attn * (attn + 1e-8).log()).sum(dim=-1).mean()
        return entropy


class GPT2BlockWithBCP(nn.Module):
    """
    Wraps a GPT-2 transformer block and splices NLIReasoningProgram into its output.

    Context is injected via set_context before each forward pass.
    """

    def __init__(self, block: nn.Module, program: NLIReasoningProgram):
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
