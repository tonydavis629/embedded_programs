"""
GPT-2 addition model with encoder-decoder split.

GPT2AdditionHybrid wraps a pretrained GPT-2 and injects a Spirit20Encoder
at an early transformer layer and a Spirit20Decoder at a late layer. The
encoder reads operand digits from early hidden states and runs the Spirit20
adder; the decoder injects result digits into late hidden states.

Also provides ``focus_loss`` (arithmetic-position-only CE) and
``diagnostic_probe`` (encoder digit accuracy / program correctness / confidence)
for use by training scripts.
"""
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS
from embedded_programs.constants import GPT2_DIM
from embedded_programs.compiled_models.addition.addition_encoder_decoder import (
    Spirit20ProgramState,
    Spirit20Encoder,
    Spirit20Decoder,
    GPT2BlockWithSpirit20Encoder,
    GPT2BlockWithSpirit20Decoder,
)


def focus_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cross-entropy restricted to arithmetic result positions (program_mask)."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch["program_mask"][:, :-1].bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def diagnostic_probe(
    model: "GPT2AdditionHybrid",
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Encoder digit accuracy, program output accuracy, and avg min confidence."""
    state = model.state
    if not state.encoder_logits:
        return {}

    digit_correct = 0
    digit_total = 0
    for bi, logits_map in state.encoder_logits.items():
        a_val = int(batch["a"][bi].item())
        b_val = int(batch["b"][bi].item())
        width = int(batch["width"][bi].item())
        if a_val < 0 or b_val < 0:
            continue
        a_digits = [int(c) for c in f"{a_val:0{width}d}"]
        b_digits = [int(c) for c in f"{b_val:0{width}d}"]
        for digits, pos_key, ab_key in [
            (a_digits, "operand_a_positions", "operand_a_abacus"),
            (b_digits, "operand_b_positions", "operand_b_abacus"),
        ]:
            positions = batch[pos_key][bi]
            abacus = batch[ab_key][bi]
            for digit_gt, pos, ab in zip(digits, positions, abacus):
                p = int(pos.item())
                ab_v = int(ab.item())
                if p >= 0:
                    key = p * 1000 + ab_v
                    if key in logits_map:
                        digit_correct += int(logits_map[key].argmax().item() == digit_gt)
                        digit_total += 1

    prog_correct = 0
    prog_total = 0
    if state.output_digits:
        for bi, out_digits in state.output_digits.items():
            rd = batch.get("result_digits")
            if rd is None:
                break
            expected = [int(d.item()) for d in rd[bi] if int(d.item()) >= 0]
            if expected and len(out_digits) >= len(expected):
                prog_correct += int(out_digits[:len(expected)] == expected)
            prog_total += 1

    conf_vals = list(state.min_confidence.values())
    return {
        "enc_digit_acc": digit_correct / max(digit_total, 1),
        "prog_correct": prog_correct / max(prog_total, 1),
        "avg_min_conf": sum(conf_vals) / len(conf_vals) if conf_vals else 0.0,
        "n_active": len(state.encoder_logits),
    }


def diagnostic_detail(
    model: "GPT2AdditionHybrid",
    batch: dict[str, torch.Tensor],
    tokenizer=None,
    max_examples: int = 3,
) -> None:
    """Print per-sample breakdown: encoder reads, program output, decoder state, model generation."""
    state = model.state
    logged = 0

    for bi in sorted(state.encoder_logits.keys()):
        if logged >= max_examples:
            break
        a_val = int(batch["a"][bi].item())
        b_val = int(batch["b"][bi].item())
        width = int(batch["width"][bi].item())
        if a_val < 0 or b_val < 0:
            continue
        expected_sum = a_val + b_val

        # What encoder read
        logits_map = state.encoder_logits[bi]
        read_a_digits = []
        read_b_digits = []
        for digits_out, pos_key, ab_key in [
            (read_a_digits, "operand_a_positions", "operand_a_abacus"),
            (read_b_digits, "operand_b_positions", "operand_b_abacus"),
        ]:
            positions = batch[pos_key][bi]
            abacus = batch[ab_key][bi]
            for pos, ab in zip(positions, abacus):
                p = int(pos.item())
                ab_v = int(ab.item())
                if p >= 0:
                    key = p * 1000 + ab_v
                    if key in logits_map:
                        digits_out.append(int(logits_map[key].argmax().item()))
                    else:
                        digits_out.append(-1)

        valid_a = [d for d in read_a_digits if d >= 0]
        read_a = int("".join(str(d) for d in valid_a)) if valid_a else -1
        valid_b = [d for d in read_b_digits if d >= 0]
        read_b = int("".join(str(d) for d in valid_b)) if valid_b else -1

        # Program output
        out_digits = state.output_digits.get(bi, [])
        # Expected result digits
        rd = batch.get("result_digits")
        expected_digits = [int(d.item()) for d in rd[bi] if int(d.item()) >= 0] if rd is not None else []

        # Decoder digits (position->digit map)
        dec_digits = state.decoder_digits.get(bi, {})
        min_conf = state.min_confidence.get(bi, 0.0)

        # What the model would predict at result positions
        pred_at_positions = {}
        if hasattr(model, '_last_logits') and model._last_logits is not None:
            logits = model._last_logits
            pred_pos = batch.get("prediction_positions")
            if pred_pos is not None:
                for j in range(pred_pos.size(1)):
                    p = int(pred_pos[bi, j].item())
                    if 0 <= p < logits.size(1):
                        top_token = int(logits[bi, p].argmax().item())
                        if tokenizer is not None:
                            pred_at_positions[p] = tokenizer.decode([top_token])
                        else:
                            pred_at_positions[p] = top_token

        print(f"  [PROBE] bi={bi}: {a_val} + {b_val} = {expected_sum}")
        print(f"    encoder_read: a={read_a} b={read_b} (gt: a={a_val} b={b_val})")
        print(f"    program_out (MSB): {out_digits[:len(expected_digits)]}")
        print(f"    expected_digits:   {expected_digits}")
        match = out_digits[:len(expected_digits)] == expected_digits if expected_digits else False
        print(f"    prog_match={match} min_conf={min_conf:.3f}")
        print(f"    decoder_positions: {dict(sorted(dec_digits.items()))}")
        if pred_at_positions:
            print(f"    model_predictions: {pred_at_positions}")
        logged += 1


class GPT2AdditionHybrid(nn.Module):
    """GPT-2 with a Spirit20 symbolic adder split across two transformer layers.

    Spirit20Encoder hooks into an early layer (strong lexical signal) to read
    operand digits and run the adder. Spirit20Decoder hooks into a late layer
    (strong semantic signal) to inject computed result digits. Both share state
    through Spirit20ProgramState.
    """

    def __init__(self, early_layer: int = 1, late_layer: int = 10):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False

        self.state = Spirit20ProgramState()
        self.encoder = Spirit20Encoder(self.state)
        self.decoder_module = Spirit20Decoder(self.state)

        self.early_layer = early_layer
        self.late_layer = late_layer

        # Wrap early layer with encoder
        encoder_wrapper = GPT2BlockWithSpirit20Encoder(
            self.model.transformer.h[early_layer],
            self.encoder,
        )
        self.model.transformer.h[early_layer] = encoder_wrapper
        self.encoder_wrapper = encoder_wrapper

        # Wrap late layer with decoder
        decoder_wrapper = GPT2BlockWithSpirit20Decoder(
            self.model.transformer.h[late_layer],
            self.decoder_module,
        )
        self.model.transformer.h[late_layer] = decoder_wrapper
        self.decoder_wrapper = decoder_wrapper

        self._digit_token_ids: list[int] | None = None
        self._boost_fraction: float = 1.0
        self._boost_rampdown: float = 1.0  # 1.0 = full boost, 0.0 = no boost
        self._confidence_threshold: float = 0.0
        self._last_logits: torch.Tensor | None = None

    def set_digit_token_ids(self, ids: list[int]) -> None:
        self._digit_token_ids = ids

    def set_boost_fraction(self, fraction: float) -> None:
        self._boost_fraction = fraction

    def set_boost_rampdown(self, fraction: float) -> None:
        """fraction: 1.0 = full boost, 0.0 = no boost"""
        self._boost_rampdown = fraction

    def set_confidence_threshold(self, threshold: float) -> None:
        self._confidence_threshold = threshold

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        # Clear shared state before each forward pass
        self.state.clear()

        context = {
            "program_mask": batch.get(
                "program_mask", torch.zeros_like(batch["input_ids"])
            ),
            "operand_a_positions": batch.get("operand_a_positions"),
            "operand_b_positions": batch.get("operand_b_positions"),
            "operand_a_abacus": batch.get("operand_a_abacus"),
            "operand_b_abacus": batch.get("operand_b_abacus"),
            "prediction_positions": batch.get("prediction_positions"),
        }
        self.encoder_wrapper.set_context(context)
        self.decoder_wrapper.set_context(context)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        # Stash logits for diagnostic probes
        self._last_logits = outputs.logits.detach()

        # Logit boost: training-only scaffold, annealed to zero via boost rampdown.
        if self.training and self.state.decoder_digits and self._digit_token_ids is not None:
            effective_boost = self.decoder_module.logit_boost * self._boost_fraction * self._boost_rampdown
            seq_len = outputs.logits.size(1)
            for bi, pd in self.state.decoder_digits.items():
                min_conf = self.state.min_confidence.get(bi, 0.0)
                if min_conf < self._confidence_threshold:
                    continue
                for pos, digit in pd.items():
                    if pos < seq_len:
                        tid = self._digit_token_ids[digit]
                        outputs.logits[bi, pos, tid] = (
                            outputs.logits[bi, pos, tid]
                            + effective_boost.to(outputs.logits.dtype)
                        )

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
        self.model.load_state_dict(payload["gpt2_state_dict"], strict=False)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_state_dict"])

    def interface_parameters(self) -> list[nn.Parameter]:
        params = []
        params.extend(self.encoder.parameters())
        params.extend(self.decoder_module.parameters())
        return params

    def base_parameters(self) -> list[nn.Parameter]:
        interface_ids = {id(p) for p in self.interface_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in interface_ids]
