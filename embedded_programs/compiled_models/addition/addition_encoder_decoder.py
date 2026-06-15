"""
Two-layer Spirit20 program: Spirit20Encoder (early layer) + Spirit20Decoder (late layer).

Spirit20Encoder sits at an early transformer layer to read operand digits and
run the frozen Spirit20Adder using strong lexical/token identity signals.
Spirit20Decoder sits at a late layer to inject result digits into hidden states
using the semantic "about to produce the answer" signal.

Both modules communicate through a shared Spirit20ProgramState dataclass.
"""
import random
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS, Spirit20Adder
from embedded_programs.constants import GPT2_DIM
from embedded_programs.embeddings.abacus import ABACUS_DIM, AbacusEmbedding

# ── Llama-local detector constants and modules ──────────────────────────
# Decoupled from expression_detector.py so the two can evolve independently.
ROLE_NONE = 0
ROLE_DIGIT = 1
ROLE_OPERATOR = 2
NUM_ROLES = 3
NUM_SIGNIFICANCE_CLASSES = 8


class AdditionExpressionDetector(nn.Module):
    """Three-head classifier with a context block for the addition encoder.

    A single self-attention layer lets each token see its neighbors before
    the role/place/op heads classify it — critical for boundary decisions
    on novel templates where pointwise features are ambiguous.
    """

    def __init__(self, hidden_dim: int, internal_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, internal_dim)
        self.self_attn = nn.MultiheadAttention(
            internal_dim, num_heads, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(internal_dim)
        self.ffn = nn.Sequential(
            nn.Linear(internal_dim, internal_dim * 2),
            nn.GELU(),
            nn.Linear(internal_dim * 2, internal_dim),
        )
        self.norm2 = nn.LayerNorm(internal_dim)
        self.role_head = nn.Linear(internal_dim, NUM_ROLES)
        self.place_head = nn.Linear(internal_dim, NUM_SIGNIFICANCE_CLASSES)
        self.op_head = nn.Linear(internal_dim, 4)  # ADD/SUB/MUL/DIV (unused for addition-only)

    def forward(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.proj(hidden_states))
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return self.role_head(x), self.place_head(x), self.op_head(x)


class AdditionResultPredictor(nn.Module):
    """Binary per-token classifier for result positions."""

    IS_NOT_RESULT = 0
    IS_RESULT = 1

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU())
        self.is_result_head = nn.Linear(128, 2)
        self.place_head = nn.Linear(128, NUM_SIGNIFICANCE_CLASSES)

    def forward(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(hidden_states)
        return self.is_result_head(features), self.place_head(features)


@dataclass
class Spirit20ProgramState:
    """Shared state between Spirit20Encoder and Spirit20Decoder."""
    encoder_logits: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    decoder_digits: dict[int, dict[int, int]] = field(default_factory=dict)
    output_digits: dict[int, list[int]] = field(default_factory=dict)
    min_confidence: dict[int, float] = field(default_factory=dict)
    early_hidden_states: torch.Tensor | None = None
    late_hidden_states: torch.Tensor | None = None

    def clear(self) -> None:
        self.encoder_logits.clear()
        self.decoder_digits.clear()
        self.output_digits.clear()
        self.min_confidence.clear()
        self.early_hidden_states = None
        self.late_hidden_states = None


class Spirit20Encoder(nn.Module):
    """Early-layer encoder: reads operand digits and runs the Spirit20Adder.

    Runs at an early transformer layer where hidden states carry strong lexical
    signal. Classifies digits via digit_classifier + AbacusEmbedding, runs the
    frozen Spirit20Adder via straight-through estimator (TF32 disabled), and
    stores results in shared state. Returns hidden states UNCHANGED.
    """

    def __init__(self, state: Spirit20ProgramState, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.state = state
        self.program = Spirit20Adder().eval()
        self.program.requires_grad_(False)
        self.abacus = AbacusEmbedding()
        self.digit_classifier = nn.Sequential(
            nn.Linear(hidden_dim + ABACUS_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
        nn.init.kaiming_normal_(self.digit_classifier[0].weight)
        nn.init.zeros_(self.digit_classifier[0].bias)
        nn.init.kaiming_normal_(self.digit_classifier[2].weight, nonlinearity='linear')
        nn.init.zeros_(self.digit_classifier[2].bias)

        self.expression_detector = AdditionExpressionDetector(hidden_dim)
        self.result_predictor = AdditionResultPredictor(hidden_dim)
        self.detector_prob: float = 0.0

    def set_detector_prob(self, prob: float) -> None:
        """Set probability of using detector predictions during training (scheduled sampling)."""
        self.detector_prob = prob

    def _digit_embeddings(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        with torch.no_grad():
            weights = self.program.embed_tokens.weight()
        return weights.to(device=device, dtype=dtype)

    def _classify_digit(self, hidden: torch.Tensor, abacus_pos: int) -> torch.Tensor:
        abacus_input = torch.tensor([abacus_pos], device=hidden.device, dtype=torch.long)
        abacus_emb = self.abacus(abacus_input).squeeze(0)
        combined = torch.cat([hidden, abacus_emb], dim=-1)
        return self.digit_classifier(combined.unsqueeze(0)).squeeze(0)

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

    def _run_program_for_sample(
        self,
        hidden_states: torch.Tensor,
        operand_a_positions: torch.Tensor,
        operand_b_positions: torch.Tensor,
        operand_a_abacus: torch.Tensor,
        operand_b_abacus: torch.Tensor,
        prediction_positions: torch.Tensor,
    ) -> tuple[dict[int, torch.Tensor], dict[int, int], list[int], float]:
        """Run Spirit20 for one sample, returning encoder logits map,
        position->digit mapping, output digits (MSB-first), and min confidence."""
        device = hidden_states.device
        work_dtype = torch.float32
        hidden_states = hidden_states.float()
        digit_embeddings = self._digit_embeddings(device, work_dtype)
        zero_embed = digit_embeddings[0]

        seq_len = hidden_states.size(0)
        a_pos = [(int(p.item()), int(ab.item())) for p, ab in zip(operand_a_positions, operand_a_abacus) if 0 <= int(p.item()) < seq_len]
        b_pos = [(int(p.item()), int(ab.item())) for p, ab in zip(operand_b_positions, operand_b_abacus) if 0 <= int(p.item()) < seq_len]
        if not a_pos or not b_pos:
            return {}, {}, [], 0.0

        encoder_logits_map: dict[int, torch.Tensor] = {}
        all_confidences: list[float] = []

        # Build Spirit20 input prefix
        prefix = [zero_embed]
        for tok_pos, abacus_pos in reversed(a_pos):
            embed, logits = self._classify_and_embed_digit(hidden_states[tok_pos], abacus_pos, digit_embeddings)
            prefix.append(embed)
            encoder_logits_map[tok_pos * 1000 + abacus_pos] = logits
            all_confidences.append(F.softmax(logits, dim=-1).max().item())
        prefix.extend([zero_embed.clone() for _ in range(9)])
        for tok_pos, abacus_pos in reversed(b_pos):
            embed, logits = self._classify_and_embed_digit(hidden_states[tok_pos], abacus_pos, digit_embeddings)
            prefix.append(embed)
            encoder_logits_map[tok_pos * 1000 + abacus_pos] = logits
            all_confidences.append(F.softmax(logits, dim=-1).max().item())
        prefix.append(zero_embed)
        prefix_hidden = torch.stack(prefix, dim=0).unsqueeze(0)

        # Run Spirit20Adder with TF32 disabled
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

        # Output digits are LSB-first from Spirit20; reverse to MSB-first
        all_output_digits_lsb = [int(oh.argmax().item()) for oh in output_one_hots]
        result_digits_msb = list(reversed(all_output_digits_lsb))
        # Strip leading zeros to match text representation
        while len(result_digits_msb) > 1 and result_digits_msb[0] == 0:
            result_digits_msb = result_digits_msb[1:]

        min_conf = min(all_confidences) if all_confidences else 0.0

        # Build position->digit mapping
        p_pos = [int(p.item()) for p in prediction_positions if int(p.item()) >= 0]
        position_digits: dict[int, int] = {}
        visible = [p for p in p_pos if p < seq_len]
        for digit, pos in zip(result_digits_msb[:len(visible)], visible):
            position_digits[pos] = digit

        return encoder_logits_map, position_digits, result_digits_msb, min_conf

    def _extract_operand_context_from_expression_detector(
        self, role_logits: torch.Tensor, operand_width: int = 10,
    ) -> dict[str, torch.Tensor]:
        """Build operand positions/abacus from expression detector role predictions.

        Uses hard argmax to find positions predicted as DIGIT, then clusters
        them by proximity (gap > 2 = new cluster). Takes the two largest
        clusters as operand_a and operand_b.
        """
        device = role_logits.device
        pred_roles = role_logits.argmax(-1)  # (T,)
        digit_positions = (pred_roles == ROLE_DIGIT).nonzero(as_tuple=True)[0].tolist()

        # Group into clusters by proximity (gap > 2 tokens = new cluster)
        clusters: list[list[int]] = []
        current: list[int] = []
        for pos in digit_positions:
            if current and pos - current[-1] > 2:
                clusters.append(current)
                current = []
            current.append(pos)
        if current:
            clusters.append(current)

        # Take two largest clusters as operands, sorted by position
        clusters.sort(key=len, reverse=True)
        operands = clusters[:2]
        operands.sort(key=lambda g: g[0])

        result: dict[str, torch.Tensor] = {}
        for oi, prefix in enumerate(["operand_a", "operand_b"]):
            pos_padded = torch.full((operand_width,), -1, dtype=torch.long, device=device)
            ab_padded = torch.zeros(operand_width, dtype=torch.long, device=device)
            if oi < len(operands):
                digits = operands[oi][:operand_width]
                n = len(digits)
                for di, pos in enumerate(digits):
                    pos_padded[di] = pos
                    ab_padded[di] = n - di  # MSD=n, LSD=1
            result[f"{prefix}_positions"] = pos_padded
            result[f"{prefix}_abacus"] = ab_padded
        return result

    def _extract_prediction_positions(
        self, result_logits: torch.Tensor, max_positions: int = OUTPUT_DIGITS,
    ) -> torch.Tensor:
        """Extract prediction positions from result predictor output (single sequence)."""
        device = result_logits.device
        is_result = result_logits.argmax(-1)  # (T,)
        positions: list[int] = []
        for t in range(is_result.size(0)):
            if is_result[t] == AdditionResultPredictor.IS_RESULT:
                positions.append(t)
        pred = torch.full((max_positions,), -1, dtype=torch.long, device=device)
        for i, p in enumerate(positions[:max_positions]):
            pred[i] = p
        return pred

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        if context is None:
            self.state.encoder_logits.clear()
            self.state.early_hidden_states = None
            return hidden_states

        op_a = context.get("operand_a_positions")
        if op_a is None:
            self.state.encoder_logits.clear()
            self.state.early_hidden_states = None
            return hidden_states

        batch_size = op_a.shape[0]
        work = hidden_states
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)

        # Cache for detector loss computation
        self.state.early_hidden_states = work.detach()
        self.state.encoder_logits.clear()

        is_active = (op_a >= 0).any(dim=1)
        if not bool(is_active.any().item()):
            return hidden_states

        active = torch.where(is_active)[0].tolist()
        for bi in active:
            # Scheduled sampling: at inference always use detector; during training
            # use detector with probability detector_prob (annealed from 0 to 1).
            use_detector = (not self.training) or (self.training and random.random() < self.detector_prob)
            if use_detector:
                role_logits, place_logits, op_logits = self.expression_detector(work[bi:bi+1])
                det_ctx = self._extract_operand_context_from_expression_detector(
                    role_logits.squeeze(0),
                )
                sample_op_a = det_ctx["operand_a_positions"]
                sample_op_a_ab = det_ctx["operand_a_abacus"]
                sample_op_b = det_ctx["operand_b_positions"]
                sample_op_b_ab = det_ctx["operand_b_abacus"]
            else:
                sample_op_a = context["operand_a_positions"][bi]
                sample_op_a_ab = context["operand_a_abacus"][bi]
                sample_op_b = context["operand_b_positions"][bi]
                sample_op_b_ab = context["operand_b_abacus"][bi]

            # Always use GT prediction positions during training — the result
            # predictor is trained via its own loss but isn't reliable enough
            # to gate position mapping (a single missed position shifts all
            # subsequent digits). At inference, use the result predictor.
            if self.training:
                pred_positions = context.get("prediction_positions")
                if pred_positions is not None:
                    sample_pred = pred_positions[bi]
                else:
                    sample_pred = torch.full((OUTPUT_DIGITS,), -1, dtype=torch.long, device=work.device)
            else:
                result_logits, result_place_logits = self.result_predictor(work[bi:bi+1])
                sample_pred = self._extract_prediction_positions(result_logits.squeeze(0))

            encoder_logits_map, position_digits, output_digits, min_conf = self._run_program_for_sample(
                work[bi],
                sample_op_a,
                sample_op_b,
                sample_op_a_ab,
                sample_op_b_ab,
                sample_pred,
            )
            self.state.encoder_logits[bi] = encoder_logits_map
            self.state.decoder_digits[bi] = position_digits
            self.state.output_digits[bi] = output_digits
            self.state.min_confidence[bi] = min_conf

        # Return hidden states UNCHANGED — decoder injection happens at the late layer
        return hidden_states

    def _device(self) -> torch.device:
        return self.digit_classifier[0].weight.device

    def encoder_supervision_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss that teaches digit_classifier to read operand digits correctly."""
        if not self.state.encoder_logits:
            return torch.tensor(0.0, device=self._device())
        total_loss = torch.tensor(0.0, device=self._device())
        count = 0
        for batch_idx, logits_map in self.state.encoder_logits.items():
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

    def expression_detector_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss on DIGIT/NONE role and place-value predictions.

        Only computed on arithmetic examples (a >= 0). Language-only examples
        contribute pure NONE signal which drowns out DIGIT learning.
        """
        if self.state.early_hidden_states is None:
            return torch.tensor(0.0, device=self._device())

        role_logits, place_logits, op_logits = self.expression_detector(self.state.early_hidden_states)
        device = role_logits.device
        B, T, _ = role_logits.shape

        # Identify arithmetic examples (language examples have a=-1)
        a_vals = batch.get("a")
        if a_vals is not None:
            is_arith = a_vals >= 0  # (B,)
        else:
            is_arith = torch.ones(B, dtype=torch.bool, device=device)

        if not is_arith.any():
            return torch.tensor(0.0, device=device)

        arith_mask = is_arith.unsqueeze(1).expand(B, T)  # (B, T)

        role_targets = torch.zeros(B, T, dtype=torch.long, device=device)  # ROLE_NONE=0
        place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

        op_a = batch.get("operand_a_positions")
        op_b = batch.get("operand_b_positions")
        width_t = batch.get("width")

        for positions in [op_a, op_b]:
            if positions is not None:
                for bi in range(B):
                    if not is_arith[bi]:
                        continue
                    w = int(width_t[bi].item()) if width_t is not None else 0
                    for j in range(positions.size(1)):
                        p = int(positions[bi, j].item())
                        if 0 <= p < T:
                            role_targets[bi, p] = ROLE_DIGIT
                            if j < w:
                                significance = w - 1 - j
                                place_targets[bi, p] = min(significance, NUM_SIGNIFICANCE_CLASSES - 1)

        # Per-class loss: equal gradient to DIGIT and NONE regardless of frequency
        flat_logits = role_logits[arith_mask].view(-1, role_logits.size(-1))
        flat_targets = role_targets[arith_mask].view(-1)
        digit_mask = flat_targets == ROLE_DIGIT
        none_mask = flat_targets == 0  # ROLE_NONE
        role_loss = torch.tensor(0.0, device=device)
        if digit_mask.any():
            role_loss = role_loss + F.cross_entropy(flat_logits[digit_mask], flat_targets[digit_mask])
        if none_mask.any():
            role_loss = role_loss + F.cross_entropy(flat_logits[none_mask], flat_targets[none_mask])

        place_valid = arith_mask & (place_targets >= 0)
        if place_valid.any():
            place_loss = F.cross_entropy(
                place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES),
                place_targets[place_valid].view(-1),
            )
        else:
            place_loss = torch.tensor(0.0, device=device)

        return role_loss + place_loss

    def result_predictor_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Cross-entropy loss on result position and place-value predictions."""
        if self.state.early_hidden_states is None:
            return torch.tensor(0.0, device=self._device())

        result_logits, place_logits = self.result_predictor(self.state.early_hidden_states)
        device = result_logits.device
        B, T, _ = result_logits.shape

        result_targets = torch.zeros(B, T, dtype=torch.long, device=device)
        place_targets = torch.full((B, T), -100, dtype=torch.long, device=device)

        pred_pos = batch.get("prediction_positions")
        res_ab = batch.get("result_abacus")

        if pred_pos is not None and res_ab is not None:
            for bi in range(B):
                valid: list[tuple[int, int]] = []
                for j in range(pred_pos.size(1)):
                    p = int(pred_pos[bi, j].item())
                    ab = int(res_ab[bi, j].item())
                    if 0 <= p < T:
                        valid.append((p, ab))
                if valid:
                    beta = min(ab for _, ab in valid)
                    for p, ab in valid:
                        result_targets[bi, p] = AdditionResultPredictor.IS_RESULT
                        place_targets[bi, p] = min(ab - beta, NUM_SIGNIFICANCE_CLASSES - 1)

        result_loss = F.cross_entropy(result_logits.view(B * T, -1), result_targets.view(B * T))

        place_valid = place_targets >= 0
        if place_valid.any():
            place_loss = F.cross_entropy(
                place_logits[place_valid].view(-1, NUM_SIGNIFICANCE_CLASSES),
                place_targets[place_valid].view(-1),
            )
        else:
            place_loss = torch.tensor(0.0, device=device)

        return result_loss + place_loss

    @torch.no_grad()
    def diagnostic_probe(
        self, hidden_states: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> dict[str, float]:
        """Run detector + digit classifier + Spirit20 on hidden states and compare to GT.

        Returns a dict of diagnostic metrics:
          det_role_acc:   fraction of tokens where DIGIT/NONE role matches GT
          det_pos_match:  fraction of GT operand positions recovered by detector
          rp_pos_match:   fraction of GT prediction positions recovered by result predictor
          prog_acc_det:   program digit accuracy using detector positions
          prog_acc_gt:    program digit accuracy using ground-truth positions
          digit_cls_acc:  digit classifier accuracy on GT positions
        """
        hidden_states = hidden_states.float()
        device = hidden_states.device
        op_a = batch.get("operand_a_positions")
        op_b = batch.get("operand_b_positions")
        if op_a is None or op_b is None:
            return {}

        B, T = hidden_states.shape[0], hidden_states.shape[1]

        # --- Expression detector role accuracy ---
        role_logits, place_logits, op_logits = self.expression_detector(hidden_states)
        pred_roles = role_logits.argmax(-1)  # (B, T)

        role_targets = torch.zeros(B, T, dtype=torch.long, device=device)
        for positions in [op_a, op_b]:
            for bi in range(B):
                for j in range(positions.size(1)):
                    p = int(positions[bi, j].item())
                    if 0 <= p < T:
                        role_targets[bi, p] = ROLE_DIGIT
        role_correct = (pred_roles == role_targets).float().mean().item()

        # DIGIT-specific metrics: recall and precision
        gt_digit_mask = role_targets == ROLE_DIGIT
        pred_digit_mask = pred_roles == ROLE_DIGIT
        n_gt_digit = gt_digit_mask.sum().item()
        n_pred_digit = pred_digit_mask.sum().item()
        digit_recall = (pred_digit_mask & gt_digit_mask).sum().item() / max(n_gt_digit, 1)
        digit_precision = (pred_digit_mask & gt_digit_mask).sum().item() / max(n_pred_digit, 1)

        # --- Position recovery: do extracted detector positions match GT? ---
        pos_match_total, pos_match_hit = 0, 0
        for bi in range(B):
            rl, pl, ol = self.expression_detector(hidden_states[bi:bi+1])
            det_ctx = self._extract_operand_context_from_expression_detector(rl.squeeze(0))
            for prefix, gt_key in [("operand_a", "operand_a_positions"), ("operand_b", "operand_b_positions")]:
                gt_positions = set()
                for j in range(batch[gt_key].size(1)):
                    p = int(batch[gt_key][bi, j].item())
                    if p >= 0:
                        gt_positions.add(p)
                det_positions = set()
                for p in det_ctx[f"{prefix}_positions"].tolist():
                    if p >= 0:
                        det_positions.add(p)
                pos_match_total += len(gt_positions)
                pos_match_hit += len(gt_positions & det_positions)
        det_pos_match = pos_match_hit / max(pos_match_total, 1)

        # --- Result predictor position recovery ---
        rp_match_total, rp_match_hit = 0, 0
        gt_pred_pos = batch.get("prediction_positions")
        if gt_pred_pos is not None:
            for bi in range(B):
                res_logits, res_place = self.result_predictor(hidden_states[bi:bi+1])
                det_pred = self._extract_prediction_positions(res_logits.squeeze(0))
                gt_set = {int(gt_pred_pos[bi, j].item()) for j in range(gt_pred_pos.size(1)) if int(gt_pred_pos[bi, j].item()) >= 0}
                det_set = {int(p.item()) for p in det_pred if int(p.item()) >= 0}
                rp_match_total += len(gt_set)
                rp_match_hit += len(gt_set & det_set)
        rp_pos_match = rp_match_hit / max(rp_match_total, 1)

        # --- Program accuracy: detector vs GT positions ---
        prog_correct_det, prog_correct_gt, prog_total = 0, 0, 0
        digit_cls_correct, digit_cls_total = 0, 0

        for bi in range(B):
            a_val = int(batch["a"][bi].item())
            b_val = int(batch["b"][bi].item())
            if a_val < 0 or b_val < 0:
                continue
            w = int(batch["width"][bi].item())
            expected_digits = [int(c) for c in f"{a_val + b_val:0{w+1}d}"]

            sample_pred = gt_pred_pos[bi] if gt_pred_pos is not None else torch.full((11,), -1, dtype=torch.long, device=device)

            # GT run
            _, _, gt_digits, _ = self._run_program_for_sample(
                hidden_states[bi],
                batch["operand_a_positions"][bi],
                batch["operand_b_positions"][bi],
                batch["operand_a_abacus"][bi],
                batch["operand_b_abacus"][bi],
                sample_pred,
            )

            # Detector run
            rl, pl, ol = self.expression_detector(hidden_states[bi:bi+1])
            det_ctx = self._extract_operand_context_from_expression_detector(rl.squeeze(0))
            _, _, det_digits, _ = self._run_program_for_sample(
                hidden_states[bi],
                det_ctx["operand_a_positions"],
                det_ctx["operand_b_positions"],
                det_ctx["operand_a_abacus"],
                det_ctx["operand_b_abacus"],
                sample_pred,
            )

            for i, exp_d in enumerate(expected_digits):
                prog_total += 1
                if i < len(gt_digits) and gt_digits[i] == exp_d:
                    prog_correct_gt += 1
                if i < len(det_digits) and det_digits[i] == exp_d:
                    prog_correct_det += 1

            # Digit classifier accuracy on GT positions
            digit_embeddings = self._digit_embeddings(device, torch.float32)
            a_digits = [int(c) for c in f"{a_val:0{w}d}"]
            b_digits = [int(c) for c in f"{b_val:0{w}d}"]
            for digits_list, pos_key, ab_key in [
                (a_digits, "operand_a_positions", "operand_a_abacus"),
                (b_digits, "operand_b_positions", "operand_b_abacus"),
            ]:
                for j, true_d in enumerate(digits_list):
                    p = int(batch[pos_key][bi, j].item())
                    ab = int(batch[ab_key][bi, j].item())
                    if p >= 0 and p < hidden_states.size(1):
                        logits = self._classify_digit(hidden_states[bi, p].float(), ab)
                        pred_d = logits.argmax(-1).item()
                        digit_cls_total += 1
                        if pred_d == true_d:
                            digit_cls_correct += 1

        return {
            "det_role_acc": role_correct,
            "det_digit_recall": digit_recall,
            "det_digit_prec": digit_precision,
            "det_n_pred": n_pred_digit,
            "det_pos_match": det_pos_match,
            "rp_pos_match": rp_pos_match,
            "prog_acc_det": prog_correct_det / max(prog_total, 1),
            "prog_acc_gt": prog_correct_gt / max(prog_total, 1),
            "digit_cls_acc": digit_cls_correct / max(digit_cls_total, 1),
        }


class Spirit20Decoder(nn.Module):
    """Late-layer decoder: injects result digits into hidden states.

    Runs at a late transformer layer where hidden states carry the semantic
    "about to produce the answer" signal. Reads computed digits from shared
    state and injects decoder(one_hot) scaled to a learned fraction of the local
    hidden-state norm (injection_ratio) into hidden states
    at result positions.
    """

    def __init__(self, state: Spirit20ProgramState, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.state = state
        self.decoder = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)

        self.injection_ratio = nn.Parameter(torch.tensor(0.2))
        self.register_buffer("logit_boost", torch.tensor(20.0))

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        if context is None:
            self.state.late_hidden_states = None
            return hidden_states

        op_a = context.get("operand_a_positions")
        if op_a is None:
            self.state.late_hidden_states = None
            return hidden_states

        batch_size = op_a.shape[0]
        work = hidden_states
        batch_first = True
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)
            batch_first = False

        # Cache for loss computation
        self.state.late_hidden_states = work.detach()

        is_active = (op_a >= 0).any(dim=1)
        if not bool(is_active.any().item()):
            return hidden_states

        active = torch.where(is_active)[0].tolist()
        for bi in active:
            if bi not in self.state.output_digits or not self.state.output_digits[bi]:
                continue

            position_digits = self.state.decoder_digits.get(bi, {})

            if position_digits:
                seq_len = work.size(1)
                for pos, digit in position_digits.items():
                    if 0 <= pos < seq_len:
                        one_hot = F.one_hot(
                            torch.tensor(digit, device=work.device), 10
                        ).float()
                        injection = self.decoder(one_hot)
                        # Norm-adaptive scaling: injection magnitude proportional
                        # to hidden state norm at this position. Detach norms so
                        # gradients flow cleanly through injection direction and
                        # injection_ratio only.
                        if batch_first:
                            hidden_vec = hidden_states[bi, pos]
                        else:
                            hidden_vec = hidden_states[pos, bi]
                        hidden_norm = hidden_vec.detach().norm().clamp(min=1e-6)
                        inj_norm = injection.detach().norm().clamp(min=1e-6)
                        scaled = self.injection_ratio * (hidden_norm / inj_norm) * injection
                        if batch_first:
                            hidden_states[bi, pos] = hidden_vec + scaled
                        else:
                            hidden_states[pos, bi] = hidden_vec + scaled

        return hidden_states

    def _device(self) -> torch.device:
        return self.decoder.weight.device

    def decoder_supervision_loss(
        self, lm_head_weight: torch.Tensor, digit_token_ids: list[int]
    ) -> torch.Tensor:
        """Cross-entropy loss that trains the decoder to project result digits into token space."""
        if not self.state.output_digits:
            return torch.tensor(0.0, device=self._device())
        dev = self._device()
        logits_list: list[torch.Tensor] = []
        targets: list[int] = []
        for bi, out_digits in self.state.output_digits.items():
            if not out_digits:
                continue
            for digit in out_digits[:OUTPUT_DIGITS]:
                one_hot = F.one_hot(torch.tensor(digit, device=dev), 10).float()
                dec_out = self.decoder(one_hot)
                vocab_logits = dec_out @ lm_head_weight.detach().T
                logits_list.append(vocab_logits)
                targets.append(digit_token_ids[digit])
        if not logits_list:
            return torch.tensor(0.0, device=self._device())
        logits_stack = torch.stack(logits_list)
        target_tensor = torch.tensor(targets, device=logits_stack.device)
        return F.cross_entropy(logits_stack, target_tensor)


class GPT2BlockWithSpirit20Encoder(nn.Module):
    """Wraps an early GPT-2 block with the Spirit20Encoder."""

    def __init__(self, block: nn.Module, encoder: Spirit20Encoder):
        super().__init__()
        self.block = block
        self.program = encoder
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program(outputs, self.context)
        hidden = self.program(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])


class GPT2BlockWithSpirit20Decoder(nn.Module):
    """Wraps a late GPT-2 block with the Spirit20Decoder."""

    def __init__(self, block: nn.Module, decoder_module: Spirit20Decoder):
        super().__init__()
        self.block = block
        self.program = decoder_module
        self.context: dict[str, Any] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.program(outputs, self.context)
        hidden = self.program(outputs[0], self.context)
        return (hidden,) + tuple(outputs[1:])
