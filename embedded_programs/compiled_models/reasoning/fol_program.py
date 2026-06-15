"""
Program bridge for first-order logic (FOL) reasoning embedded in GPT-2.

SlotEncoder attends over the full residual stream to produce SoftBCPInputs;
SoftBCPEngine provides training gradients while the discretized truth table
is fed to the FOL engine for inference answers.
"""
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.reasoning.fol import (
    UniversalFOLTransformer,
    ENTITIES,
    UNARY_PREDICATES,
    N_ENTITIES,
    encode_kb,
    extract_facts,
)
from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPOutput
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder

GPT2_DIM = 768
N_UNARY = len(UNARY_PREDICATES)


class FrozenFOLProgram(nn.Module):
    """
    Bridges GPT-2 hidden states and FOL inference via SlotEncoder extraction.

    SlotEncoder extracts structured inputs; SoftBCPEngine runs differentiable
    forward chaining for training; the discretized truth table is converted to
    unary_facts for the FOL engine at inference time.
    """

    def __init__(self):
        super().__init__()
        self.slot_encoder = SlotEncoder(
            hidden_dim=GPT2_DIM,
            n_entity_slots=N_ENTITIES,
            n_pred_slots=N_UNARY,
        )
        self.soft_engine = SoftBCPEngine(n_pred_slots=N_UNARY)
        self.hard_engine = HardMatrixEngine()
        self.fol_engine = UniversalFOLTransformer()
        self.register_buffer("logit_boost", torch.tensor(20.0))
        self.beta: float = 15.0

        self.last_answers: dict[int, tuple[int, int]] | None = None
        self.last_soft_logits: torch.Tensor | None = None
        self.last_soft_output: SoftBCPOutput | None = None
        self.last_slot_attn: torch.Tensor | None = None

    def _run_fol_from_truth_table(self, hard_tt: np.ndarray, binary_facts: list, query_eid: int, query_pid: int) -> int:
        """Build KB from discretized truth table and run FOL engine."""
        unary_facts: dict[str, set[str]] = {}
        for ent_idx in range(min(N_ENTITIES, hard_tt.shape[0])):
            for pred_idx in range(min(N_UNARY, hard_tt.shape[1])):
                if hard_tt[ent_idx, pred_idx] > 0.5:
                    ent_name = ENTITIES[ent_idx]
                    pred_name = UNARY_PREDICATES[pred_idx]
                    unary_facts.setdefault(ent_name, set()).add(pred_name)
        unary_facts_list = {k: list(v) for k, v in unary_facts.items()}
        X = encode_kb(unary_facts_list, binary_facts)
        X_out, _, _ = self.fol_engine.forward(X, verbose=False)

        computed_unary, _ = extract_facts(X_out)
        query_entity_name = ENTITIES[query_eid]
        query_pred_name = UNARY_PREDICATES[query_pid]
        return 1 if query_pred_name in computed_unary.get(query_entity_name, set()) else 0

    def forward(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        self.last_answers = {}
        self.last_soft_logits = None
        self.last_soft_output = None
        self.last_slot_attn = None
        if context is None:
            return hidden_states

        is_fol = context.get("is_fol")
        if is_fol is None or not bool(is_fol.any().item()):
            return hidden_states

        batch_first = True
        batch_size = int(is_fol.shape[0])
        if hidden_states.ndim == 3 and hidden_states.shape[0] != batch_size and hidden_states.shape[1] == batch_size:
            batch_first = False
        work = hidden_states if batch_first else hidden_states.transpose(0, 1)

        active = torch.where(is_fol)[0]
        if len(active) == 0:
            return hidden_states

        active_hidden = work[active]
        active_mask = context["attention_mask"][active]

        bcp_inputs = self.slot_encoder(active_hidden, active_mask)
        self.last_slot_attn = bcp_inputs.slot_attn_weights

        # Soft path (for training loss)
        output = self.soft_engine(bcp_inputs, beta=self.beta)
        self.last_soft_logits = output.answer_logits
        self.last_soft_output = output

        # Hard path: discretize truth table, feed to FOL engine
        hard_tt = (bcp_inputs.truth_table.detach() > 0.5).float().cpu().numpy()

        for local_idx, batch_idx in enumerate(active.tolist()):
            query_eid = int(context["query_entity_id"][batch_idx].item())
            query_pid = int(context["query_pred_id"][batch_idx].item())
            binary_facts = context.get("_binary_facts", {}).get(batch_idx, [])

            answer = self._run_fol_from_truth_table(
                hard_tt[local_idx], binary_facts, query_eid, query_pid,
            )
            pred_pos = int(context["prediction_position"][batch_idx].item())
            self.last_answers[batch_idx] = (answer, pred_pos)

        return hidden_states

    def _device(self) -> torch.device:
        return self.logit_boost.device

    def soft_answer_loss(self, oracle_answers: dict[int, int]) -> torch.Tensor:
        """
        Decomposed loss between SoftBCPEngine outputs and oracle labels.

        For FOL, oracle labels are 0=Yes, 1=No. Maps to Known/Unknown + True/False:
        both Yes and No are Known; polarity 0=Yes(True), 1=No(False).
        """
        if self.last_soft_output is None or not oracle_answers:
            return torch.tensor(0.0, device=self._device())
        is_fol = self._last_is_fol
        active = torch.where(is_fol)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in oracle_answers:
                indices.append(local_idx)
                fol_answer = oracle_answers[batch_idx]
                targets.append(0 if fol_answer == 1 else 1)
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
        """Decomposed loss using text-derived labels instead of oracle labels.

        For FOL, text labels are 0=Yes, 1=No. Maps same as soft_answer_loss:
        both Yes and No are Known; polarity 0=Yes(True), 1=No(False).
        """
        if self.last_soft_output is None or not text_answers:
            return torch.tensor(0.0, device=self._device())
        is_fol = self._last_is_fol
        active = torch.where(is_fol)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in text_answers:
                indices.append(local_idx)
                fol_answer = text_answers[batch_idx]
                targets.append(0 if fol_answer == 1 else 1)
        if not indices:
            return torch.tensor(0.0, device=self._device())
        return self._decomposed_loss(self.last_soft_output, indices, targets)

    def slot_attention_loss(self, entity_positions: dict[int, list[int]]) -> torch.Tensor:
        """Supervise entity slot attention toward known entity token positions."""
        if self.last_slot_attn is None:
            return torch.tensor(0.0, device=self._device())
        is_fol = self._last_is_fol
        active = torch.where(is_fol)[0].tolist()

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


class GPT2BlockWithFOL(nn.Module):
    """
    Wraps a GPT-2 transformer block and splices FrozenFOLProgram into its output.
    """

    def __init__(self, block: nn.Module, program: FrozenFOLProgram):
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
