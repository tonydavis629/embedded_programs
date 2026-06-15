"""
Dual-program hybrid model running Spirit20 (addition) and Kinematics in one forward pass.

A single GPT-2 transformer layer (default layer 6) is replaced by
GPT2BlockWithDualPrograms, which runs the block normally and then dispatches to
Spirit20EmbeddedProgram for addition samples and FrozenKinematicsProgram for
kinematics samples.  Each program derives its active rows from position metadata
(operand positions for addition, input positions for kinematics).

A learned TokenRouter (decoder router) produces per-token gate values that control
logit boosting for BOTH programs symmetrically.

A learned EncoderRouter predicts token roles, place-values, and equation types from
hidden states. During training it is supervised against ground-truth metadata; at
inference it replaces all metadata dependencies.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.kinematics.kinematics_program import (
    FrozenKinematicsProgram,
)
from embedded_programs.compiled_models.addition.addition_adder import (
    OUTPUT_DIGITS,
)
from embedded_programs.compiled_models.addition.addition_program import (
    Spirit20EmbeddedProgram,
)
from embedded_programs.constants import DEFAULT_LAYER_INDEX, GPT2_DIM
from embedded_programs.data.combined import INPUT_POS_SIZE
from embedded_programs.data.kinematics import OUT_WIDTH as KIN_OUT_WIDTH
from embedded_programs.models.addition.encoder_router import (
    EncoderRouter,
    extract_kinematics_context,
    extract_spirit20_context,
)


class TokenRouter(nn.Module):
    """Per-token gating network that learns which program to activate.

    Takes hidden states from the transformer block and outputs sigmoid gate
    values for each program (addition gate, kinematics gate) at every token
    position.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, T, hidden_dim)
        return torch.sigmoid(self.net(hidden_states))  # (B, T, 2)


class GPT2BlockWithDualPrograms(nn.Module):
    """
    GPT-2 transformer block extended with two embedded programs, a decoder router,
    and an encoder router.

    After the wrapped block's forward pass:
    1. The encoder router predicts token roles, place-values, and equation types.
    2. During training, ground-truth metadata is used for program contexts.
       During inference, encoder router predictions replace all metadata.
    3. Hidden states are routed through Spirit20 and Kinematics programs.
    4. The decoder router produces per-token gates for logit boosting.
    """

    def __init__(
        self,
        block: nn.Module,
        spirit20: Spirit20EmbeddedProgram,
        kinematics: FrozenKinematicsProgram,
    ):
        super().__init__()
        self.block = block
        self.spirit20 = spirit20
        self.kinematics = kinematics
        self.router = TokenRouter()
        self.encoder_router = EncoderRouter()
        self.context: dict[str, Any] | None = None
        self.last_gates: torch.Tensor | None = None
        self.last_encoder_router_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def set_context(self, ctx: dict[str, Any] | None) -> None:
        self.context = ctx

    def forward(self, *args, **kwargs):
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            hidden = outputs
        else:
            hidden = outputs[0]

        if self.context is not None:
            # Run decoder router on hidden states
            if hidden.ndim == 3:
                self.last_gates = self.router(hidden)
            else:
                self.last_gates = None

            # Run encoder router
            attention_mask = self.context.get("attention_mask")
            if hidden.ndim == 3:
                role_logits, place_logits, eq_logits = self.encoder_router(
                    hidden, attention_mask
                )
                self.last_encoder_router_outputs = (role_logits, place_logits, eq_logits)
            else:
                self.last_encoder_router_outputs = None

            if self.training:
                # Use ground-truth metadata during training
                arith_ctx = {
                    "program_mask": self.context["program_mask"],
                    "operand_a_positions": self.context["operand_a_positions"],
                    "operand_b_positions": self.context["operand_b_positions"],
                    "operand_a_abacus": self.context["operand_a_abacus"],
                    "operand_b_abacus": self.context["operand_b_abacus"],
                    "prediction_positions": self.context["prediction_positions_arith"],
                }
                hidden = self.spirit20(hidden, arith_ctx)

                kin_ctx = {
                    "program_mask": self.context["program_mask"],
                    "input_positions": self.context["input_positions"],
                    "input_abacus": self.context["input_abacus"],
                    "prediction_positions": self.context["prediction_positions_kin"],
                    "equation_type": self.context["equation_type"],
                }
                hidden = self.kinematics(hidden, kin_ctx)
            else:
                # Inference: use encoder router predictions
                B = hidden.size(0)
                if self.last_encoder_router_outputs is not None:
                    r_logits, p_logits, e_logits = self.last_encoder_router_outputs

                    # Build per-sample contexts from router predictions
                    # Arithmetic
                    arith_a_pos_list = []
                    arith_b_pos_list = []
                    arith_a_ab_list = []
                    arith_b_ab_list = []
                    pred_pos_arith_list = []
                    for bi in range(B):
                        ctx_i = extract_spirit20_context(
                            r_logits[bi], p_logits[bi], hidden.size(1)
                        )
                        arith_a_pos_list.append(ctx_i["operand_a_positions"])
                        arith_b_pos_list.append(ctx_i["operand_b_positions"])
                        arith_a_ab_list.append(ctx_i["operand_a_abacus"])
                        arith_b_ab_list.append(ctx_i["operand_b_abacus"])
                        # Use ground-truth prediction positions if available, else use -1
                        pp = self.context.get("prediction_positions_arith")
                        if pp is not None:
                            pred_pos_arith_list.append(pp[bi])
                        else:
                            pred_pos_arith_list.append(
                                torch.full((OUTPUT_DIGITS,), -1, dtype=torch.long, device=hidden.device)
                            )

                    arith_ctx = {
                        "program_mask": self.context.get(
                            "program_mask", torch.zeros(B, hidden.size(1), dtype=torch.long, device=hidden.device)
                        ),
                        "operand_a_positions": torch.stack(arith_a_pos_list).to(hidden.device),
                        "operand_b_positions": torch.stack(arith_b_pos_list).to(hidden.device),
                        "operand_a_abacus": torch.stack(arith_a_ab_list).to(hidden.device),
                        "operand_b_abacus": torch.stack(arith_b_ab_list).to(hidden.device),
                        "prediction_positions": torch.stack(pred_pos_arith_list).to(hidden.device),
                    }
                    hidden = self.spirit20(hidden, arith_ctx)

                    # Kinematics
                    inp_pos_list = []
                    inp_ab_list = []
                    eq_type_list = []
                    pred_pos_kin_list = []
                    for bi in range(B):
                        ctx_i = extract_kinematics_context(
                            r_logits[bi], p_logits[bi], e_logits[bi], INPUT_POS_SIZE
                        )
                        inp_pos_list.append(ctx_i["input_positions"])
                        inp_ab_list.append(ctx_i["input_abacus"])
                        eq_type_list.append(ctx_i["equation_type"])
                        pp = self.context.get("prediction_positions_kin")
                        if pp is not None:
                            pred_pos_kin_list.append(pp[bi])
                        else:
                            pred_pos_kin_list.append(
                                torch.full((KIN_OUT_WIDTH,), -1, dtype=torch.long, device=hidden.device)
                            )

                    kin_ctx = {
                        "program_mask": self.context.get(
                            "program_mask", torch.zeros(B, hidden.size(1), dtype=torch.long, device=hidden.device)
                        ),
                        "input_positions": torch.stack(inp_pos_list).to(hidden.device),
                        "input_abacus": torch.stack(inp_ab_list).to(hidden.device),
                        "prediction_positions": torch.stack(pred_pos_kin_list).to(hidden.device),
                        "equation_type": torch.stack(eq_type_list).to(hidden.device),
                    }
                    hidden = self.kinematics(hidden, kin_ctx)
                else:
                    hidden = self.spirit20(hidden, None)
                    hidden = self.kinematics(hidden, None)
        else:
            self.last_gates = None
            self.last_encoder_router_outputs = None
            hidden = self.spirit20(hidden, None)
            hidden = self.kinematics(hidden, None)

        if isinstance(outputs, torch.Tensor):
            return hidden
        return (hidden,) + tuple(outputs[1:])


class AdditionKinematicsHybridGPT2LM(nn.Module):
    """
    Full hybrid GPT-2 model supporting simultaneous addition and kinematics tasks.

    Replaces one GPT-2 layer with GPT2BlockWithDualPrograms, giving the model access
    to both Spirit20EmbeddedProgram and FrozenKinematicsProgram in a single forward
    pass.  A learned TokenRouter (decoder router) produces per-token gates that control
    logit boosting for BOTH programs symmetrically.  A learned EncoderRouter predicts
    token metadata, replacing ground-truth dependencies at inference.
    """

    def __init__(self, layer_index: int = DEFAULT_LAYER_INDEX):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.spirit20 = Spirit20EmbeddedProgram()
        self.kinematics = FrozenKinematicsProgram()
        self.layer_index = layer_index
        wrapped = GPT2BlockWithDualPrograms(
            self.model.transformer.h[layer_index],
            self.spirit20,
            self.kinematics,
        )
        self.model.transformer.h[layer_index] = wrapped
        self.wrapper = wrapped
        self._digit_token_ids: list[int] | None = None

    def set_digit_token_ids(self, ids: list[int]) -> None:
        self._digit_token_ids = ids

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        context = {
            "program_mask": batch.get(
                "program_mask", torch.zeros_like(batch["input_ids"])
            ),
            "operand_a_positions": batch.get("operand_a_positions"),
            "operand_b_positions": batch.get("operand_b_positions"),
            "operand_a_abacus": batch.get("operand_a_abacus"),
            "operand_b_abacus": batch.get("operand_b_abacus"),
            "prediction_positions_arith": batch.get("prediction_positions_arith"),
            "input_positions": batch.get("input_positions"),
            "input_abacus": batch.get("input_abacus"),
            "prediction_positions_kin": batch.get("prediction_positions_kin"),
            "equation_type": batch.get("equation_type"),
            "attention_mask": batch.get("attention_mask"),
        }
        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        gates = self.wrapper.last_gates  # (B, T, 2) or None

        # Symmetric logit boosting for Spirit20 (gate 0)
        if self.spirit20.last_decoder_digits:
            boost = self.spirit20.logit_boost
            rpos = batch.get("result_boost_positions_arith")
            rtid = batch.get("result_boost_token_ids_arith")
            if rpos is not None and rtid is not None:
                for bi in self.spirit20.last_decoder_digits.keys():
                    for i in range(rpos.size(1)):
                        pos = int(rpos[bi, i].item())
                        tid = int(rtid[bi, i].item())
                        seq_len = outputs.logits.size(1)
                        if 0 <= pos < seq_len and tid >= 0:
                            gate_val = gates[bi, pos, 0].item() if gates is not None else 1.0
                            if gate_val > 0.5:
                                outputs.logits[bi, pos, tid] = (
                                    outputs.logits[bi, pos, tid]
                                    + boost.to(outputs.logits.dtype) * gate_val
                                )
            elif self._digit_token_ids is not None:
                seq_len = outputs.logits.size(1)
                for bi, pd in self.spirit20.last_decoder_digits.items():
                    for pos, digit in pd.items():
                        if pos < seq_len:
                            gate_val = gates[bi, pos, 0].item() if gates is not None else 1.0
                            if gate_val > 0.5:
                                tid = self._digit_token_ids[digit]
                                outputs.logits[bi, pos, tid] = (
                                    outputs.logits[bi, pos, tid]
                                    + boost.to(outputs.logits.dtype) * gate_val
                                )

        # Symmetric logit boosting for Kinematics (gate 1)
        if self.kinematics.last_decoder_digits:
            boost = self.kinematics.logit_boost
            rpos = batch.get("result_boost_positions_kin")
            rtid = batch.get("result_boost_token_ids_kin")
            if rpos is not None and rtid is not None:
                for bi in self.kinematics.last_decoder_digits.keys():
                    for i in range(rpos.size(1)):
                        pos = int(rpos[bi, i].item())
                        tid = int(rtid[bi, i].item())
                        seq_len = outputs.logits.size(1)
                        if 0 <= pos < seq_len and tid >= 0:
                            gate_val = gates[bi, pos, 1].item() if gates is not None else 1.0
                            if gate_val > 0.5:
                                outputs.logits[bi, pos, tid] = (
                                    outputs.logits[bi, pos, tid]
                                    + boost.to(outputs.logits.dtype) * gate_val
                                )
            elif self._digit_token_ids is not None:
                seq_len = outputs.logits.size(1)
                for bi, pd in self.kinematics.last_decoder_digits.items():
                    for pos, digit in pd.items():
                        if pos < seq_len:
                            gate_val = gates[bi, pos, 1].item() if gates is not None else 1.0
                            if gate_val > 0.5:
                                tid = self._digit_token_ids[digit]
                                outputs.logits[bi, pos, tid] = (
                                    outputs.logits[bi, pos, tid]
                                    + boost.to(outputs.logits.dtype) * gate_val
                                )

        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def router_loss(self, gates: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Token-level BCE between gate predictions and labels derived from prediction positions."""
        if gates is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        B, T, _ = gates.shape
        device = gates.device
        target = torch.zeros(B, T, 2, device=device)

        pred_arith = batch.get("prediction_positions_arith")
        pred_kin = batch.get("prediction_positions_kin")

        if pred_arith is not None:
            for bi in range(B):
                for j in range(pred_arith.size(1)):
                    p = int(pred_arith[bi, j].item())
                    if 0 <= p < T:
                        target[bi, p, 0] = 1.0

        if pred_kin is not None:
            for bi in range(B):
                for j in range(pred_kin.size(1)):
                    p = int(pred_kin[bi, j].item())
                    if 0 <= p < T:
                        target[bi, p, 1] = 1.0

        mask = target.sum(-1) > 0  # only supervise at prediction positions
        if not mask.any():
            return torch.tensor(0.0, device=device)
        with torch.autocast("cuda", enabled=False):
            return F.binary_cross_entropy(gates[mask].float(), target[mask].float())

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"], strict=False)

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)
