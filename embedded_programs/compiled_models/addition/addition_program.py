"""
Bridge between LLM hidden states and the frozen Spirit20Adder symbolic solver.

This module sits at the boundary between the learned LLM representations and the
analytically-derived Spirit20 arithmetic engine.  A trainable digit_classifier reads
hidden states at operand token positions (augmented with AbacusEmbedding) and produces
soft digit distributions.  A straight-through estimator passes hard digit decisions
into the non-differentiable Spirit20Adder while preserving gradients through the soft
probabilities.  A per-position decoder maps each output digit one-hot (10-dim) to
hidden_dim and stores position→digit mappings for downstream logit boosting gated
by the decoder router.  TF32 matmul precision is temporarily disabled during program
execution to prevent carry-bit corruption.

Two output paths are supported:
- ``forward()``: returns hidden states **unmodified**, stores position→digit maps for
  downstream logit boosting (GPT-2, addition_kinematics).
- ``forward_broadcast()``: concatenates all output digit one-hots into a 110-dim vector,
  projects through ``broadcast_decoder`` into hidden_dim, and **adds** the result to
  every position (Llama broadcast path).

An ``OperandDetector`` predicts token roles (none / operand_a / operand_b) and
place-values from hidden states, enabling inference without ground-truth position
metadata.
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS, Spirit20Adder
from embedded_programs.constants import GPT2_DIM
from embedded_programs.embeddings.abacus import ABACUS_DIM, AbacusEmbedding


class OperandDetector(nn.Module):
    """Predicts token roles and place-values from transformer hidden states.

    Two heads share a feature extractor:
      - role_head: per-token classification into 3 roles (NONE, OPERAND_A, OPERAND_B)
      - place_head: per-token place-value prediction (0=ones .. 9=billions)
    """

    ROLE_NONE = 0
    ROLE_OPERAND_A = 1
    ROLE_OPERAND_B = 2
    NUM_ROLES = 3
    NUM_PLACE_VALUES = 10

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU())
        self.role_head = nn.Linear(128, self.NUM_ROLES)
        self.place_head = nn.Linear(128, self.NUM_PLACE_VALUES)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(hidden_states)       # (B, T, 128)
        role_logits = self.role_head(features)       # (B, T, 3)
        place_logits = self.place_head(features)     # (B, T, 10)
        return role_logits, place_logits


class Spirit20EmbeddedProgram(nn.Module):
    """
    Trainable interface that connects LLM hidden states to the frozen Spirit20Adder.

    The digit_classifier (MLP over hidden_dim + AbacusEmbedding) reads each operand
    token and produces 10-class logits.  Abacus positions encode the place-value of
    each token so the classifier is position-aware without relying on learned positional
    embeddings alone.  A straight-through estimator converts soft probabilities to hard
    one-hot vectors for the non-differentiable adder while keeping the gradient path
    through the soft branch.

    The per-position decoder maps each output digit one-hot (10-dim) through a
    Linear(10, hidden_dim) layer and stores position→digit mappings in
    last_decoder_digits for downstream logit boosting gated by the decoder router.
    Hidden states are returned unmodified; output injection happens via logit boosting
    in the model wrapper, symmetric with the kinematics program.

    TF32 matmul is disabled around the adder forward pass because reduced precision
    corrupts carry propagation.
    """

    def __init__(self, randomize_program: bool = False, random_seed: int = 0, hidden_dim: int = GPT2_DIM):
        super().__init__()
        base_program = Spirit20Adder().eval()
        if randomize_program:
            base_program = base_program.randomized_copy(random_seed)
        self.program = base_program
        self.program.requires_grad_(False)
        self.program.eval()
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(hidden_dim + ABACUS_DIM, 32), nn.ReLU(), nn.Linear(32, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)
        self.decoder = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("logit_boost", torch.tensor(20.0))

        # Broadcast path: projects concatenated output one-hots into hidden_dim
        self.broadcast_decoder = nn.Linear(OUTPUT_DIGITS * 10, hidden_dim, bias=False)
        nn.init.normal_(self.broadcast_decoder.weight, mean=0.0, std=0.02)
        self.broadcast_logit_scale = nn.Parameter(torch.tensor(1.0))

        # Operand detector: predicts token roles and place-values from hidden states
        self.operand_detector = OperandDetector(hidden_dim)

        self.last_program_mask: torch.Tensor | None = None
        self.last_encoder_logits: dict[int, dict[int, torch.Tensor]] | None = None
        self.last_decoder_digits: dict[int, dict[int, int]] | None = None
        self.last_output_digits: dict[int, list[int]] | None = None
        self.last_hidden_states: torch.Tensor | None = None

    def _digit_embeddings(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        with torch.no_grad():
            weights = self.program.embed_tokens.weight()
        return weights.to(device=device, dtype=dtype)

    def _classify_digit(self, hidden: torch.Tensor, abacus_pos: int) -> torch.Tensor:
        abacus_input = torch.tensor([abacus_pos], device=hidden.device, dtype=torch.long)
        abacus_emb = self.abacus(abacus_input).squeeze(0)
        combined = torch.cat([hidden, abacus_emb], dim=-1)
        logits = self.digit_classifier(combined.unsqueeze(0)).squeeze(0)
        return logits

    def _classify_and_embed_digit(
        self,
        hidden: torch.Tensor,
        abacus_pos: int,
        digit_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._classify_digit(hidden, abacus_pos)
        probs = F.softmax(logits, dim=-1)
        hard = F.one_hot(probs.argmax(-1), 10).float()
        probs_st = hard + probs - probs.detach()
        spirit_embed = probs_st @ digit_embeddings
        return spirit_embed, logits

    def _straight_through_digit_hidden(
        self,
        logits: torch.Tensor,
        digit_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        hard_index = torch.argmax(probs, dim=-1)
        hard_probs = F.one_hot(hard_index, num_classes=probs.size(-1)).to(probs.dtype)
        probs = hard_probs + probs - probs.detach()
        return torch.matmul(probs, digit_embeddings)

    def _run_program_for_sample_core(
        self,
        hidden_states: torch.Tensor,
        operand_a_positions: torch.Tensor,
        operand_b_positions: torch.Tensor,
        operand_a_abacus: torch.Tensor,
        operand_b_abacus: torch.Tensor,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, list[int]]:
        """Run Spirit20 for one sample, returning encoder logits map,
        concatenated output one-hots (110-dim), and output digit values."""
        device = hidden_states.device
        work_dtype = torch.float32
        hidden_states = hidden_states.float()
        digit_embeddings = self._digit_embeddings(device, work_dtype)
        zero_embed = digit_embeddings[0]

        seq_len = hidden_states.size(0)
        a_pos = [(int(p.item()), int(ab.item())) for p, ab in zip(operand_a_positions, operand_a_abacus) if 0 <= int(p.item()) < seq_len]
        b_pos = [(int(p.item()), int(ab.item())) for p, ab in zip(operand_b_positions, operand_b_abacus) if 0 <= int(p.item()) < seq_len]
        if not a_pos or not b_pos:
            return {}, torch.zeros(OUTPUT_DIGITS * 10, device=device), []

        encoder_logits_map: dict[int, torch.Tensor] = {}

        prefix = [zero_embed]
        for tok_pos, abacus_pos in reversed(a_pos):
            embed, logits = self._classify_and_embed_digit(hidden_states[tok_pos], abacus_pos, digit_embeddings)
            prefix.append(embed)
            encoder_logits_map[tok_pos * 1000 + abacus_pos] = logits
        prefix.extend([zero_embed.clone() for _ in range(9)])
        for tok_pos, abacus_pos in reversed(b_pos):
            embed, logits = self._classify_and_embed_digit(hidden_states[tok_pos], abacus_pos, digit_embeddings)
            prefix.append(embed)
            encoder_logits_map[tok_pos * 1000 + abacus_pos] = logits
        prefix.append(zero_embed)
        prefix_hidden = torch.stack(prefix, dim=0).unsqueeze(0)

        output_one_hots: list[torch.Tensor] = []
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for _ in range(OUTPUT_DIGITS):
                with torch.autocast("cuda", enabled=False):
                    logits = self.program.forward_hidden(prefix_hidden)[:, -1, :]
                next_hidden = self._straight_through_digit_hidden(logits, digit_embeddings)
                pred_digit = logits.squeeze(0).argmax(-1)
                output_one_hots.append(F.one_hot(pred_digit, 10).float())
                prefix_hidden = torch.cat([prefix_hidden, next_hidden.unsqueeze(1)], dim=1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        all_output_digits = [int(oh.argmax().item()) for oh in output_one_hots]
        one_hots_cat = torch.cat(output_one_hots, dim=-1)  # (110,)

        return encoder_logits_map, one_hots_cat, all_output_digits

    def _run_program_for_sample(
        self,
        hidden_states: torch.Tensor,
        operand_a_positions: torch.Tensor,
        operand_b_positions: torch.Tensor,
        operand_a_abacus: torch.Tensor,
        operand_b_abacus: torch.Tensor,
        prediction_positions: torch.Tensor,
    ) -> tuple[dict[int, torch.Tensor], dict[int, int], list[int]]:
        """Run Spirit20 for one sample, returning encoder logits map,
        position→digit mapping, and the list of output digit values."""
        encoder_logits_map, _one_hots_cat, all_output_digits = self._run_program_for_sample_core(
            hidden_states, operand_a_positions, operand_b_positions,
            operand_a_abacus, operand_b_abacus,
        )
        if not all_output_digits:
            return {}, {}, []

        seq_len = hidden_states.size(0)
        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]

        # Build position→digit mapping for logit boosting
        # Output digits are in reverse order (LSB first), prediction positions
        # are in text order (MSB first). Reverse to align.
        result_digits_msb = list(reversed(all_output_digits))
        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p < seq_len]
        for digit, pos in zip(result_digits_msb[:len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, all_output_digits

    def forward(self, hidden_states: torch.Tensor, context: dict[str, torch.Tensor] | None) -> torch.Tensor:
        batch_first = True
        if context is not None:
            op_a = context["operand_a_positions"]
            batch_size = op_a.shape[0]
            if hidden_states.ndim == 3 and hidden_states.shape[0] != batch_size and hidden_states.shape[1] == batch_size:
                batch_first = False
        work_hidden = hidden_states if batch_first else hidden_states.transpose(0, 1)

        if context is None:
            self.last_program_mask = None
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            self.last_hidden_states = None
            return hidden_states

        self.last_hidden_states = work_hidden.detach()

        op_a = context["operand_a_positions"]
        is_active = (op_a >= 0).any(dim=1)
        if not bool(is_active.any().item()):
            self.last_program_mask = context["program_mask"].detach()
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            return hidden_states

        self.last_program_mask = context["program_mask"].detach()
        self.last_encoder_logits = {}
        self.last_decoder_digits = {}
        self.last_output_digits = {}
        active = torch.where(is_active)[0].tolist()
        for batch_index in active:
            encoder_logits_map, position_digits, output_digits = self._run_program_for_sample(
                work_hidden[batch_index],
                context["operand_a_positions"][batch_index],
                context["operand_b_positions"][batch_index],
                context["operand_a_abacus"][batch_index],
                context["operand_b_abacus"][batch_index],
                context["prediction_positions"][batch_index],
            )
            self.last_encoder_logits[batch_index] = encoder_logits_map
            self.last_decoder_digits[batch_index] = position_digits
            self.last_output_digits[batch_index] = output_digits

        # Return hidden states unmodified — output injection happens via
        # logit boosting in the model wrapper, gated by the decoder router.
        return hidden_states

    def _extract_operand_context_from_detector(
        self, role_logits: torch.Tensor, place_logits: torch.Tensor, operand_width: int = 10,
    ) -> dict[str, torch.Tensor]:
        """Build operand positions/abacus tensors from detector predictions for a single sequence."""
        device = role_logits.device
        roles = role_logits.argmax(-1)    # (T,)
        places = place_logits.argmax(-1)  # (T,)

        result: dict[str, torch.Tensor] = {}
        for role_id, prefix in [
            (OperandDetector.ROLE_OPERAND_A, "operand_a"),
            (OperandDetector.ROLE_OPERAND_B, "operand_b"),
        ]:
            mask = roles == role_id
            positions = torch.where(mask)[0]
            if len(positions) > 0:
                significances = places[positions]
                order = significances.argsort(descending=True)
                positions = positions[order]
                significances = significances[order]
                abacus = significances + 1
            else:
                positions = torch.tensor([], dtype=torch.long, device=device)
                abacus = torch.tensor([], dtype=torch.long, device=device)
            n = len(positions)
            pos_padded = torch.full((operand_width,), -1, dtype=torch.long, device=device)
            ab_padded = torch.zeros(operand_width, dtype=torch.long, device=device)
            pos_padded[:min(n, operand_width)] = positions[:operand_width]
            ab_padded[:min(n, operand_width)] = abacus[:operand_width]
            result[f"{prefix}_positions"] = pos_padded
            result[f"{prefix}_abacus"] = ab_padded
        return result

    def forward_broadcast(self, hidden_states: torch.Tensor, context: dict[str, torch.Tensor] | None) -> torch.Tensor:
        """Forward with broadcast decoder — adds program output to all positions."""
        batch_first = True
        if context is not None:
            op_a = context["operand_a_positions"]
            batch_size = op_a.shape[0]
            if hidden_states.ndim == 3 and hidden_states.shape[0] != batch_size and hidden_states.shape[1] == batch_size:
                batch_first = False
        work_hidden = hidden_states if batch_first else hidden_states.transpose(0, 1)

        if context is None:
            self.last_program_mask = None
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            self.last_hidden_states = None
            return hidden_states

        B, T, _H = work_hidden.shape
        self.last_hidden_states = work_hidden.detach()

        op_a = context["operand_a_positions"]
        is_active = (op_a >= 0).any(dim=1)
        if not bool(is_active.any().item()):
            self.last_program_mask = context["program_mask"].detach()
            self.last_encoder_logits = None
            self.last_decoder_digits = {}
            self.last_output_digits = {}
            return hidden_states

        self.last_program_mask = context["program_mask"].detach()
        self.last_encoder_logits = {}
        self.last_decoder_digits = {}
        self.last_output_digits = {}

        broadcast_addition = torch.zeros_like(work_hidden)
        active = torch.where(is_active)[0].tolist()

        for batch_index in active:
            # At inference, use detector predictions instead of ground-truth positions
            if not self.training:
                role_logits, place_logits = self.operand_detector(work_hidden[batch_index:batch_index+1])
                det_ctx = self._extract_operand_context_from_detector(
                    role_logits.squeeze(0), place_logits.squeeze(0),
                )
                sample_op_a = det_ctx["operand_a_positions"]
                sample_op_a_ab = det_ctx["operand_a_abacus"]
                sample_op_b = det_ctx["operand_b_positions"]
                sample_op_b_ab = det_ctx["operand_b_abacus"]
            else:
                sample_op_a = context["operand_a_positions"][batch_index]
                sample_op_a_ab = context["operand_a_abacus"][batch_index]
                sample_op_b = context["operand_b_positions"][batch_index]
                sample_op_b_ab = context["operand_b_abacus"][batch_index]

            encoder_logits_map, one_hots_cat, output_digits = self._run_program_for_sample_core(
                work_hidden[batch_index],
                sample_op_a, sample_op_b,
                sample_op_a_ab, sample_op_b_ab,
            )
            self.last_encoder_logits[batch_index] = encoder_logits_map
            self.last_output_digits[batch_index] = output_digits

            broadcast_vec = self.broadcast_logit_scale * self.broadcast_decoder(one_hots_cat)
            broadcast_addition[batch_index] = broadcast_vec.unsqueeze(0)

        # Out-of-place add for gradient checkpointing compatibility
        result = work_hidden + broadcast_addition
        if not batch_first:
            result = result.transpose(0, 1)
        return result

    def operand_detector_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss on role and place-value predictions vs ground-truth positions.

        Uses hidden states cached during the most recent forward/forward_broadcast call.
        """
        if self.last_hidden_states is None:
            return torch.tensor(0.0, device=self._device())

        role_logits, place_logits = self.operand_detector(self.last_hidden_states)
        device = role_logits.device
        B, T, _ = role_logits.shape

        # --- Role targets ---
        role_targets = torch.zeros(B, T, dtype=torch.long, device=device)
        op_a = batch.get("operand_a_positions")
        op_b = batch.get("operand_b_positions")
        if op_a is not None:
            for bi in range(B):
                for j in range(op_a.size(1)):
                    p = int(op_a[bi, j].item())
                    if 0 <= p < T:
                        role_targets[bi, p] = OperandDetector.ROLE_OPERAND_A
        if op_b is not None:
            for bi in range(B):
                for j in range(op_b.size(1)):
                    p = int(op_b[bi, j].item())
                    if 0 <= p < T:
                        role_targets[bi, p] = OperandDetector.ROLE_OPERAND_B

        role_loss = F.cross_entropy(role_logits.view(B * T, -1), role_targets.view(B * T))

        # --- Place-value targets (only at operand tokens) ---
        non_none_mask = role_targets != OperandDetector.ROLE_NONE
        if non_none_mask.any():
            place_targets = torch.zeros(B, T, dtype=torch.long, device=device)
            width_t = batch.get("width")
            if op_a is not None and width_t is not None:
                for bi in range(B):
                    w = int(width_t[bi].item())
                    for j in range(op_a.size(1)):
                        p = int(op_a[bi, j].item())
                        if 0 <= p < T and j < w:
                            significance = w - 1 - j
                            place_targets[bi, p] = min(significance, OperandDetector.NUM_PLACE_VALUES - 1)
            if op_b is not None and width_t is not None:
                for bi in range(B):
                    w = int(width_t[bi].item())
                    for j in range(op_b.size(1)):
                        p = int(op_b[bi, j].item())
                        if 0 <= p < T and j < w:
                            significance = w - 1 - j
                            place_targets[bi, p] = min(significance, OperandDetector.NUM_PLACE_VALUES - 1)
            place_loss = F.cross_entropy(place_logits[non_none_mask], place_targets[non_none_mask])
        else:
            place_loss = torch.tensor(0.0, device=device)

        return role_loss + place_loss

    def _device(self) -> torch.device:
        return self.decoder.weight.device

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Cross-entropy loss supervising the digit_classifier on ground-truth operand digits.

        Iterates over all active batch samples, looks up the true digit at each operand
        token position from the batch metadata, and computes cross-entropy against the
        logits cached in last_encoder_logits during the most recent forward pass.
        Returns mean loss over all classified positions, or 0 if none were active.
        """
        if self.last_encoder_logits is None:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0
        for batch_idx, logits_map in self.last_encoder_logits.items():
            a_val = int(batch["a"][batch_idx].item())
            b_val = int(batch["b"][batch_idx].item())
            width = int(batch["width"][batch_idx].item())
            a_digits = [int(c) for c in f"{a_val:0{width}d}"]
            b_digits = [int(c) for c in f"{b_val:0{width}d}"]
            a_pos = batch["operand_a_positions"][batch_idx]
            a_abacus = batch["operand_a_abacus"][batch_idx]
            b_pos = batch["operand_b_positions"][batch_idx]
            b_abacus = batch["operand_b_abacus"][batch_idx]
            for digit, pos, ab in zip(a_digits, a_pos, a_abacus):
                p = int(pos.item())
                ab_val = int(ab.item())
                if p >= 0:
                    key = p * 1000 + ab_val
                    if key in logits_map:
                        total_loss = total_loss + F.cross_entropy(
                            logits_map[key].unsqueeze(0),
                            torch.tensor([digit], device=self._device()),
                        )
                        count += 1
            for digit, pos, ab in zip(b_digits, b_pos, b_abacus):
                p = int(pos.item())
                ab_val = int(ab.item())
                if p >= 0:
                    key = p * 1000 + ab_val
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
        digit token id.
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


class GPT2BlockWithEmbeddedProgram(nn.Module):
    """
    Wraps a single transformer block and appends a Spirit20EmbeddedProgram call.

    After the wrapped block processes its inputs normally, the embedded program reads
    the resulting hidden states and runs the Spirit20 solver for any active addition
    samples in the batch.  The solver stores position→digit mappings for downstream
    logit boosting.  Context (operand positions, abacus indices, etc.) is injected
    per-forward via set_context and cleared afterward to avoid stale state.
    """

    def __init__(self, block: nn.Module, embedded_program: Spirit20EmbeddedProgram):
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
