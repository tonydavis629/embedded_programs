"""
Bridge between GPT-2 hidden states and the LoopedKinematicTransformer solver.

FrozenKinematicsProgram is injected at a mid-network layer. A digit classifier
reads input values from GPT-2 hidden states using Abacus positional encodings,
dispatches to the kinematic engine based on equation type (single-phase,
two-phase, or coast), and stores predicted output digits so the surrounding
model can apply logit boosts or supervision losses.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.kinematics.kinematics import (
    LoopedKinematicTransformer,
    OUT_V1,
    OUT_DX1,
    OUT_V2,
    OUT_DX_TOTAL,
)
from embedded_programs.constants import GPT2_DIM
from embedded_programs.data.kinematics import (
    OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    EQ_SINGLE_V,
    EQ_SINGLE_DX,
    EQ_TWO_PHASE_V,
    EQ_TWO_PHASE_DX,
    EQ_COAST_DX,
)
from embedded_programs.embeddings.abacus import AbacusEmbedding, ABACUS_DIM


def digits_to_number(digits: list[int]) -> int:
    n = 0
    for d in digits:
        n = n * 10 + d
    return n


def number_to_digits(n: int, width: int) -> list[int]:
    s = f"{n:0{width}d}"
    return [int(c) for c in s[-width:]]


class FrozenKinematicsProgram(nn.Module):
    """Symbolic kinematics program embedded inside a GPT-2 transformer block.

    On each forward pass the program reads token-level digit logits from GPT-2
    hidden states, selects the appropriate kinematic equation set via
    equation_type, calls the compiled LoopedKinematicTransformer, and records
    output digits for downstream logit boosting and supervision losses.
    Input extraction uses AbacusEmbedding-augmented classifiers keyed by
    (sequence position, abacus position) pairs supplied in the batch context.
    """

    def __init__(self):
        super().__init__()
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(GPT2_DIM + ABACUS_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.decoder = nn.Linear(10, GPT2_DIM, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("logit_boost", torch.tensor(20.0))

        self.transformer = LoopedKinematicTransformer()
        self.last_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_decoder_digits: dict[int, dict[int, int]] | None = None
        self.last_output_digits: dict[int, list[int]] | None = None

    def _classify_digit(self, hidden: torch.Tensor, abacus_pos: int) -> torch.Tensor:
        ab_input = torch.tensor([abacus_pos], device=hidden.device, dtype=torch.long)
        ab_emb = self.abacus(ab_input).squeeze(0)
        combined = torch.cat([hidden, ab_emb], dim=-1)
        return self.digit_classifier(combined.unsqueeze(0)).squeeze(0)

    def _read_digits_abacus(
        self,
        hidden_states: torch.Tensor,
        positions: list[int],
        abacus_positions: list[int],
    ) -> tuple[list[int], dict[int, torch.Tensor]]:
        digits = []
        logits_map = {}
        seq_len = hidden_states.size(0)
        for pos, ab_pos in zip(positions, abacus_positions):
            if pos < 0 or pos >= seq_len:
                break
            logits = self._classify_digit(hidden_states[pos].float(), ab_pos)
            digits.append(int(logits.argmax().item()))
            logits_map[pos * 1000 + ab_pos] = logits
        return digits, logits_map

    def _run_program(
        self,
        hidden_states: torch.Tensor,
        input_positions_flat,
        input_abacus_flat,
        prediction_positions,
        eq_type: int,
    ):
        encoder_logits_map: dict[int, torch.Tensor] = {}
        input_groups = []
        for gi in range(MAX_INPUT_GROUPS):
            start = gi * MAX_DIGITS_PER_GROUP
            positions = [
                int(input_positions_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_GROUP)
            ]
            abacus_pos = [
                int(input_abacus_flat[start + j].item())
                for j in range(MAX_DIGITS_PER_GROUP)
            ]
            valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
            if valid_pos:
                valid_p = [v[0] for v in valid_pos]
                valid_a = [v[1] for v in valid_pos]
                digits, lm = self._read_digits_abacus(hidden_states, valid_p, valid_a)
                encoder_logits_map.update(lm)
                input_groups.append(digits)
            else:
                input_groups.append([])

        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]
        if not p_pos:
            return encoder_logits_map, {}, []

        vals = []
        for dg in input_groups:
            vals.append(digits_to_number(dg) if dg else 0)

        if eq_type in (EQ_SINGLE_V, EQ_SINGLE_DX):
            v0, a, t = vals[0], vals[1], vals[2]
            x_out, _ = self.transformer.forward(v0, a, t)
            result = (
                int(round(x_out[OUT_V1]))
                if eq_type == EQ_SINGLE_V
                else int(round(x_out[OUT_DX1]))
            )
        elif eq_type in (EQ_TWO_PHASE_V, EQ_TWO_PHASE_DX):
            v0, a1, t1, a2, t2 = vals[0], vals[1], vals[2], vals[3], vals[4]
            x_out, _ = self.transformer.forward(v0, a1, t1, a2, t2)
            result = (
                int(round(x_out[OUT_V2]))
                if eq_type == EQ_TWO_PHASE_V
                else int(round(x_out[OUT_DX_TOTAL]))
            )
        elif eq_type == EQ_COAST_DX:
            v0, a, t1, t2 = vals[0], vals[1], vals[2], vals[3]
            x_out, _ = self.transformer.forward(v0, a, t1, 0, t2)
            result = int(round(x_out[OUT_DX_TOTAL]))
        else:
            result = 0

        out_digits = number_to_digits(max(0, result), OUT_WIDTH)

        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p < hidden_states.size(0)]
        for digit, pos in zip(out_digits[: len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, out_digits

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        if context is None:
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            return hidden_states

        inp = context.get("input_positions")
        if inp is None:
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            return hidden_states

        is_active = (inp >= 0).any(dim=1)
        if not bool(is_active.any().item()):
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            return hidden_states

        batch_first = True
        batch_size = inp.shape[0]
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            batch_first = False
        work = hidden_states if batch_first else hidden_states.transpose(0, 1)

        self.last_encoder_logits = {}
        self.last_decoder_digits = {}
        self.last_output_digits = {}

        active = torch.where(is_active)[0].tolist()
        for bi in active:
            encoder_logits_map, position_digits, out_digits = self._run_program(
                work[bi],
                context["input_positions"][bi],
                context["input_abacus"][bi],
                context["prediction_positions"][bi],
                int(context["equation_type"][bi].item()),
            )
            self.last_encoder_logits[bi] = encoder_logits_map
            self.last_decoder_digits[bi] = position_digits
            self.last_output_digits[bi] = out_digits

        return hidden_states

    def _device(self) -> torch.device:
        return self.decoder.weight.device

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss supervising the digit classifier on known input values.

        Iterates over every (batch index, input group) pair where a ground-truth
        value is available in batch["input_vals"], reconstructs the expected digit
        sequence, and accumulates cross-entropy against the cached classifier logits
        from the most recent forward pass. Returns mean loss over all supervised digits.
        """
        if self.last_encoder_logits is None:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0
        for bi, logits_map in self.last_encoder_logits.items():
            for gi in range(MAX_INPUT_GROUPS):
                val = int(batch["input_vals"][bi, gi].item())
                if val < 0:
                    continue
                start = gi * MAX_DIGITS_PER_GROUP
                valid_info = []
                for j in range(MAX_DIGITS_PER_GROUP):
                    p = int(batch["input_positions"][bi, start + j].item())
                    ab = int(batch["input_abacus"][bi, start + j].item())
                    if p >= 0:
                        valid_info.append((p, ab))
                width = len(valid_info)
                if width == 0:
                    continue
                digits = [int(c) for c in f"{val:0{width}d}"]
                for digit, (pos, ab) in zip(digits, valid_info):
                    key = pos * 1000 + ab
                    if key in logits_map:
                        total_loss = total_loss + F.cross_entropy(
                            logits_map[key].unsqueeze(0),
                            torch.tensor([digit], device=self._device()),
                        )
                        count += 1
        return total_loss / max(count, 1)

    def decoder_supervision_loss(
        self, lm_head_weight: torch.Tensor, digit_token_ids: list[int]
    ) -> torch.Tensor:
        """Cross-entropy loss training the decoder to project engine output digits into GPT-2 token space.

        For each predicted output digit the decoder projects a one-hot digit vector
        through self.decoder into GPT-2 embedding space, scores it against the frozen
        lm_head weight matrix, and computes cross-entropy against the corresponding
        digit token id. Encourages the decoder embedding to align with the language
        model's token representations for '0'–'9'.
        """
        if not self.last_decoder_digits:
            return torch.tensor(0.0, device=self._device())
        logits_list: list[torch.Tensor] = []
        targets: list[int] = []
        for position_digits in self.last_decoder_digits.values():
            for _pos, digit in position_digits.items():
                one_hot = F.one_hot(
                    torch.tensor(digit, device=self._device()), 10
                ).float()
                dec_out = self.decoder(one_hot)
                logits_list.append(dec_out @ lm_head_weight.detach().T)
                targets.append(digit_token_ids[digit])
        if not logits_list:
            return torch.tensor(0.0, device=self._device())
        logits_stack = torch.stack(logits_list)
        target_tensor = torch.tensor(targets, device=logits_stack.device)
        return F.cross_entropy(logits_stack, target_tensor)


class GPT2BlockWithKinematicsProgram(nn.Module):
    def __init__(self, block: nn.Module, program: FrozenKinematicsProgram):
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
