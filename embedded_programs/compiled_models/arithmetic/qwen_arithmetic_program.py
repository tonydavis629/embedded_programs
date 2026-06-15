"""
Two-layer arithmetic program for Qwen: encoder at early layer, post-norm decoder injection.

QwenArithmeticEncoder sits at an early Qwen layer (strong lexical signal) to read
operand digits and run the symbolic arithmetic engine.  QwenArithmeticDecoder computes
cross-attention over digit slots using hidden states captured at a late layer,
then injects the result into logit space AFTER RMSNorm -- bypassing the norm
dilution problem that plagued hidden-state injection.

Both modules communicate through the shared ArithmeticProgramState dataclass from
arithmetic_program.py.

Mirrors arithmetic_llama.py but adapted for Qwen3-0.6B (28 layers, hidden_dim=1024).
Includes __getattr__ proxy on block wrappers required by Qwen's gradient checkpointing.
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    ArithmeticEncoder,
    ArithmeticProgramState,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ExpressionDetector,
    ResultPositionPredictor,
    result_predictor_loss,
    extract_result_positions,
)
from embedded_programs.constants import QWEN_DIM
from embedded_programs.data.arithmetic import OUT_WIDTH


class QwenArithmeticEncoder(ArithmeticEncoder):
    """ArithmeticEncoder defaulting to QWEN_DIM (1024)."""

    def __init__(self, state: ArithmeticProgramState, hidden_dim: int = QWEN_DIM):
        # ArithmeticEncoder.__init__ hardcodes GPT2_DIM in its layers.
        # We call nn.Module.__init__ directly and rebuild with correct dim.
        nn.Module.__init__(self)
        self.state = state
        self.detector_prob: float = 0.0

        from embedded_programs.embeddings.abacus import AbacusEmbedding, ABACUS_DIM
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

        self.expression_detector = ExpressionDetector(hidden_dim)


class QwenArithmeticDecoder(nn.Module):
    """Cross-attention decoder with post-norm logit-space injection.

    At the decoder layer, hidden states are captured (detached) for later use.
    After the full model forward (RMSNorm + lm_head), the injection is computed
    from the captured hidden states and added directly to logits.

    Also runs the ResultPositionPredictor on captured hidden states to fill
    state.decoder_digits during detector-mode inference.
    """

    def __init__(self, state: ArithmeticProgramState, hidden_dim: int = QWEN_DIM):
        super().__init__()
        self.state = state
        key_dim = 64

        # Digit slot embeddings: learnable keys for each of the OUT_WIDTH digit positions
        self.digit_slot_keys = nn.Parameter(torch.randn(OUT_WIDTH, key_dim) * 0.02)
        # Project one-hot digit (10) -> value vector
        self.digit_value_proj = nn.Linear(10, hidden_dim, bias=False)
        nn.init.normal_(self.digit_value_proj.weight, mean=0.0, std=0.02)
        # Project hidden state -> query
        self.query_proj = nn.Linear(hidden_dim, key_dim, bias=False)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)

        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        self.detector_prob: float = 0.0

        self.result_predictor = ResultPositionPredictor(hidden_dim)

    def forward(
        self, hidden_states: torch.Tensor, context: dict[str, Any] | None
    ) -> torch.Tensor:
        """Capture hidden states at decoder layer; return them UNCHANGED.

        No injection here -- injection happens post-norm in compute_logit_injection().
        Also runs ResultPositionPredictor to fill decoder_digits when in detector mode.
        """
        if context is None:
            self.state.late_hidden_states = None
            return hidden_states

        is_arith = context.get("is_general_arithmetic")
        if is_arith is None or not bool(is_arith.any().item()):
            self.state.late_hidden_states = None
            return hidden_states

        batch_size = int(is_arith.shape[0])
        work = hidden_states
        if (
            hidden_states.ndim == 3
            and hidden_states.shape[0] != batch_size
            and hidden_states.shape[1] == batch_size
        ):
            work = hidden_states.transpose(0, 1)

        self.state.late_hidden_states = work.detach()

        # Run ResultPositionPredictor for detector path
        active = torch.where(is_arith)[0].tolist()
        for bi in active:
            if bi not in self.state.output_digits or not self.state.output_digits[bi]:
                continue

            out_digits = self.state.output_digits[bi]
            position_digits = self.state.decoder_digits.get(bi, {})

            use_detector = (not self.training) or (torch.rand(1).item() < self.detector_prob)

            if use_detector:
                sample_hidden = work[bi:bi+1].detach()
                result_logits, result_place_logits = self.result_predictor(sample_hidden)
                res_ctx = extract_result_positions(
                    result_logits.squeeze(0), result_place_logits.squeeze(0),
                )
                if res_ctx is not None:
                    pred_positions = res_ctx["prediction_positions"]
                    position_digits = {}
                    visible = [p for p in pred_positions if 0 <= p < work.size(1)]
                    for digit, pos in zip(out_digits[:len(visible)], visible):
                        position_digits[pos] = digit
                    self.state.decoder_digits[bi] = position_digits

        return hidden_states

    def compute_logit_injection(
        self, lm_head_weight: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute logit-space injection from detached hidden states.

        Called AFTER the model forward pass (outside gradient checkpoint region).
        Uses captured hidden states to compute cross-attention queries, then
        projects injection through lm_head to get logit perturbations.

        Only injects at decoder_digits positions (result positions), so
        non-arithmetic tokens are completely unaffected.

        Returns (N, V) logit injection tensor, or None if nothing to inject.
        """
        device = self._device()
        base_hidden = self.state.late_hidden_states  # (B, T, D), detached
        if base_hidden is None or not self.state.decoder_digits or not self.state.output_digits:
            return None

        with torch.autocast("cuda", enabled=False):
            base_hidden = base_hidden.float()
            lm_w = lm_head_weight.float()  # (V, D) -- NOT detached
            hidden_dim = base_hidden.shape[-1]

            injection_list: list[torch.Tensor] = []
            coords: list[tuple[int, int]] = []

            for bi, position_digits in self.state.decoder_digits.items():
                if not position_digits:
                    continue
                out_digits = self.state.output_digits.get(bi, [])
                if not out_digits:
                    continue

                # Build digit values from decoder params
                digit_values = []
                for d in out_digits[:OUT_WIDTH]:
                    oh = F.one_hot(torch.tensor(d, device=device), 10).float()
                    digit_values.append(self.digit_value_proj(oh))
                while len(digit_values) < OUT_WIDTH:
                    digit_values.append(torch.zeros(hidden_dim, device=device))
                digit_values_t = torch.stack(digit_values)  # (OUT_WIDTH, D)

                for pos in position_digits:
                    if pos < 0 or pos >= base_hidden.shape[1]:
                        continue
                    h = base_hidden[bi, pos]  # (D,) detached
                    query = self.query_proj(h)
                    attn_logits = query @ self.digit_slot_keys.float().T
                    attn_weights = F.softmax(attn_logits, dim=-1)
                    injection = self.logit_scale * (attn_weights @ digit_values_t)
                    injection_list.append(injection)
                    coords.append((bi, pos))

            if not injection_list:
                return None

            # Batch project through lm_head: (N, D) @ (D, V) -> (N, V)
            inj_stack = torch.stack(injection_list)  # (N, D)
            logit_deltas = inj_stack @ lm_w.T  # (N, V)

            self._injection_coords = coords
            return logit_deltas

    def decoder_residual_loss(
        self,
        ln_f: nn.Module,
        lm_head_weight: torch.Tensor,
        digit_token_ids: list[int],
    ) -> torch.Tensor:
        """Cross-attention injection projected through lm_head digit rows.

        Auxiliary loss that trains cross-attention routing (query_proj,
        digit_slot_keys) to select the correct digit for each position.
        Projects through 10 digit rows only (not full vocab).
        """
        device = self._device()
        base_hidden = self.state.late_hidden_states  # (B, T, D), already detached
        if base_hidden is None or not self.state.decoder_digits or not self.state.output_digits:
            return torch.tensor(0.0, device=device)

        with torch.autocast("cuda", enabled=False):
            base_hidden = base_hidden.float()
            digit_ids_tensor = torch.tensor(digit_token_ids, device=device)
            digit_w = lm_head_weight[digit_ids_tensor].float()  # (10, D)
            hidden_dim = base_hidden.shape[-1]

            injection_list: list[torch.Tensor] = []
            targets: list[int] = []

            for bi, position_digits in self.state.decoder_digits.items():
                if not position_digits:
                    continue
                out_digits = self.state.output_digits.get(bi, [])
                if not out_digits:
                    continue

                digit_values = []
                for d in out_digits[:OUT_WIDTH]:
                    oh = F.one_hot(torch.tensor(d, device=device), 10).float()
                    digit_values.append(self.digit_value_proj(oh))
                while len(digit_values) < OUT_WIDTH:
                    digit_values.append(torch.zeros(hidden_dim, device=device))
                digit_values_t = torch.stack(digit_values)

                for pos, digit in position_digits.items():
                    if pos < 0 or pos >= base_hidden.shape[1]:
                        continue
                    h_base = base_hidden[bi, pos]
                    query = self.query_proj(h_base)
                    attn_logits = query @ self.digit_slot_keys.float().T
                    attn_weights = F.softmax(attn_logits, dim=-1)
                    injection = self.logit_scale * (attn_weights @ digit_values_t)
                    injection_list.append(injection)
                    targets.append(digit)

            if not injection_list:
                return torch.tensor(0.0, device=device)

            inj_stack = torch.stack(injection_list)
            logits = inj_stack @ digit_w.T
            target_tensor = torch.tensor(targets, device=device)
            return F.cross_entropy(logits, target_tensor)

    def decoder_supervision_loss(
        self, lm_head_weight: torch.Tensor, digit_token_ids: list[int]
    ) -> torch.Tensor:
        """Direct decoder supervision: project one-hot digits through full lm_head.

        Trains digit_value_proj direction. lm_head detached so gradient flows
        only to decoder params.
        """
        device = self._device()
        if not self.state.output_digits:
            return torch.tensor(0.0, device=device)

        with torch.autocast("cuda", enabled=False):
            lm_w = lm_head_weight.detach().float()
            logits_list: list[torch.Tensor] = []
            targets: list[int] = []

            for bi, out_digits in self.state.output_digits.items():
                for digit in out_digits[:OUT_WIDTH]:
                    one_hot = F.one_hot(torch.tensor(digit, device=device), 10).float()
                    dec_out = self.logit_scale * self.digit_value_proj(one_hot)
                    vocab_logits = dec_out @ lm_w.T
                    logits_list.append(vocab_logits)
                    targets.append(digit_token_ids[digit])

            if not logits_list:
                return torch.tensor(0.0, device=device)

            return F.cross_entropy(
                torch.stack(logits_list),
                torch.tensor(targets, device=device),
            )

    def result_pred_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute result position predictor loss using cached late hidden states."""
        if self.state.late_hidden_states is None:
            return torch.tensor(0.0, device=self._device())
        return result_predictor_loss(self.result_predictor, self.state.late_hidden_states, batch)

    def _device(self) -> torch.device:
        return self.digit_value_proj.weight.device


class QwenBlockWithArithmeticEncoder(nn.Module):
    """Wraps a Qwen transformer block with the QwenArithmeticEncoder."""

    def __init__(self, block: nn.Module, encoder: QwenArithmeticEncoder):
        super().__init__()
        self.block = block
        self.program = encoder
        self.context: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        hidden = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
        hidden = self.program(hidden, self.context)
        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])


class QwenBlockWithArithmeticDecoder(nn.Module):
    """Wraps a Qwen transformer block with the QwenArithmeticDecoder."""

    def __init__(self, block: nn.Module, decoder_module: QwenArithmeticDecoder):
        super().__init__()
        self.block = block
        self.program = decoder_module
        self.context: dict[str, Any] | None = None

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        hidden = outputs[0] if not isinstance(outputs, torch.Tensor) else outputs
        hidden = self.program(hidden, self.context)
        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])
