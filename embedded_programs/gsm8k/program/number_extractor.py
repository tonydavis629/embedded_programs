"""Compiled in-graph number extraction: ``input_ids`` -> leaf values + span positions.

The deployed arith graph must take ONLY the tokenized prompt — number detection, value,
and digit-position tracking have to happen in the forward pass, not in Python (the hard
constraint forbids parsing values out-of-graph). This module is that compiled component:
the single source of truth that replaces ``_NUMBER_RE`` + ``value_to_sci_components`` +
the position bookkeeping in :func:`build_op_inference_sample`. It is bit-faithful to that
Python builder (parity test) while being all-tensor and ONNX-exportable.

How it reads a number, mirroring ``value_to_sci_components`` / ``_render_candidate_mentions``:

* Qwen3.5 tokenizes numbers digit-by-digit with contiguous ids (``'0'..'9'`` -> 15..24,
  ``'.'`` -> 13, ``'-'`` -> 12). Those ids are baked CONSTANTS at construction (a vocab
  fact, asserted contiguous), so digit detection is a range check — no parsing.
* A *run* is a maximal block of digit tokens, with an interior ``.`` and correctly
  grouped thousands commas allowed inside it. The first ``SCI_MAX_OPERANDS`` runs in
  text order become the leaves (same cap as the builder's ``mentions[:16]``).
* Per run: positional mantissa ``m = Σ d·10^place``, exponent ``-(digits after the point)``,
  negated if a ``-`` sits immediately before the run, then trailing-zeros stripped by the
  solver's :func:`canonicalize`. This yields the SAME per-leaf canonical ``(m, e)`` the
  builder writes into ``input_vals`` / ``input_exponents``.
* ``input_positions`` scatters each run's digit-token indices into its 20-slot mantissa
  block (``[m_sign, m_digit×9, e_sign, e_digit×9]``), the exact layout the builder writes,
  so :func:`pool_event_reps` reads identical spans. Natural surfaces carry no separate
  exponent-digit or sign tokens (the builder leaves those slots ``-1``), so only the
  mantissa-digit slots are populated.

The 16-run loop is a bounded unroll (like the DPLL ``n_max × max_steps`` unroll); it uses
only ``cumsum`` / gather / scatter, all ONNX-supported, so the whole stack exports cleanly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.gsm8k.program.arithmetic_solver import canonicalize
from embedded_programs.core.token_facts import (
    build_digit_lut,
    digit_mask_value,
    last_token_id,
)
from embedded_programs.compilers.arithmetic import (
    ARITH_SCI_DIGITS_PER_GROUP,
    ARITH_SCI_MANTISSA_SIGN,
    MAX_MANTISSA_DIGITS,
    SCI_INPUT_POS_SIZE,
    SCI_MAX_OPERANDS,
)

_POW10_MAX = 18  # 10^18 < 9.2e18 fits int64; real WP mantissas are < 10^9


def tokenize_prompt(tokenizer, prompt: str) -> list[int]:
    """Raw question text -> token ids ending at ``Answer:`` + ``eos`` (no padding).

    The single source of truth for the deployed read's tokenization: the question
    ends at ``Answer:`` (no result in context), then an ``eos``. :meth:`ArithReader.encode`
    pads this to ``SEQ_LEN`` for the static ONNX graph; the grounded speaker uses it
    tight (batch 1) for its single-model read. Number detection/values/positions are
    NOT done here — the in-graph :class:`ArithNumberExtractor` does that from ``input_ids``.
    """
    text = prompt.rstrip()
    if not text.endswith("Answer:"):
        text = text + "\nAnswer:"
    return tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]


class ArithNumberExtractor(nn.Module):
    """``input_ids[B,T]`` -> ``(input_positions[B,320], leaf_m[B,n_slots], leaf_e, num_operands)``.

    Parameter-free, all-tensor, ONNX-exportable. Baked digit/point/minus token ids are the
    only construction-time input (a vocabulary fact); everything in :meth:`forward` is shape-
    static tensor ops over a bounded 16-run unroll.
    """

    def __init__(
        self,
        tokenizer,
        *,
        max_operands: int = SCI_MAX_OPERANDS,
        n_slots: int,
        group_width: int = ARITH_SCI_DIGITS_PER_GROUP,
        sci_layout: bool = True,
    ) -> None:
        super().__init__()
        self.max_operands = int(max_operands)
        self.n_slots = int(n_slots)
        self.group_width = int(group_width)
        self.pos_size = self.max_operands * self.group_width
        # The arith ONNX graph writes positions into a fixed SCI_INPUT_POS_SIZE buffer.
        # Readers that pool spans themselves (e.g. long passages with more than 16 numbers)
        # are not bound by that layout and pass sci_layout=False.
        assert not sci_layout or self.pos_size <= SCI_INPUT_POS_SIZE

        # Digit detection via a shared LUT (token id -> value); family-agnostic since Gemma's
        # digit ids are single-token but scattered, so a range check would wrongly reject them.
        self.register_buffer("digit_lut", build_digit_lut(tokenizer), persistent=False)
        self.point_id = last_token_id(tokenizer, ".")
        # Qwen can fuse a preceding blank with the minus. These remain vocabulary
        # facts baked at construction, not text rewriting in the deployed path.
        self.register_buffer("minus_ids", torch.tensor(sorted({last_token_id(tokenizer, p + "-")
                             for p in ("", " ", "\n")})), persistent=False)
        self.comma_id = last_token_id(tokenizer, ",")
        self.register_buffer(
            "pow10",
            torch.tensor([10 ** k for k in range(_POW10_MAX + 1)], dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor):
        ids = input_ids.long()
        B, T = ids.shape
        device = ids.device
        ar = torch.arange(T, device=device).view(1, T)
        zcol = torch.zeros(B, 1, dtype=torch.bool, device=device)

        is_digit, digit_val = digit_mask_value(self.digit_lut, ids)  # digit_val valid where is_digit
        is_point = ids == self.point_id
        is_minus = (ids.unsqueeze(-1) == self.minus_ids).any(-1)

        # Number punctuation is recognized from tokens in the graph. Commas need
        # exactly three following digits, so a list such as "1,2,3" stays three leaves.
        prev_digit = torch.cat([zcol, is_digit[:, :-1]], 1)
        next_digit = torch.cat([is_digit[:, 1:], zcol], 1)
        point_interior = is_point & prev_digit & next_digit
        padded_digits = torch.nn.functional.pad(is_digit, (4, 4), value=False)
        grouped_comma = (ids == self.comma_id) & prev_digit & next_digit
        for offset in (2, 3):
            grouped_comma = grouped_comma & padded_digits[:, 4 + offset:T + 4 + offset]
        grouped_comma = grouped_comma & ~padded_digits[:, 8:T + 8] & ~padded_digits[:, :T]
        in_number = is_digit | point_interior | grouped_comma

        prev_in_number = torch.cat([zcol, in_number[:, :-1]], 1)
        run_start = in_number & ~prev_in_number                   # first (digit) token of a run
        run_id = torch.cumsum(run_start.long(), 1) * in_number.long()  # 1.. inside runs, 0 outside
        prev_minus = torch.cat([zcol, is_minus[:, :-1]], 1)

        num_operands = run_start.long().sum(1).clamp(max=self.max_operands)  # first 16, text order

        m_cols, e_cols, pos_blocks = [], [], []
        for r in range(self.max_operands):
            in_run = run_id == (r + 1)
            dig_r = is_digit & in_run                             # this run's digit tokens
            within = torch.cumsum(dig_r.long(), 1) - 1            # 0-indexed digit order (where dig_r)
            length = dig_r.long().sum(1, keepdim=True)            # [B,1]

            # mantissa magnitude: Σ d · 10^(length-1-place_from_left)
            place = (length - 1 - within).clamp(0, _POW10_MAX)
            mant_abs = (dig_r.long() * digit_val * self.pow10[place]).sum(1)   # [B]
            # exponent: -(digits following this run's interior point)
            after_point = torch.cumsum((point_interior & in_run).long(), 1) >= 1
            n_frac = (dig_r & after_point).long().sum(1)          # [B]
            # sign: a '-' immediately before the run's first digit
            neg = (run_start & in_run & prev_minus).any(1)        # [B]
            m, e = canonicalize(torch.where(neg, -mant_abs, mant_abs), -n_frac)
            m_cols.append(m)
            e_cols.append(e)

            # scatter the first MAX_MANTISSA_DIGITS digit-token indices into the run's block.
            in_slots = dig_r & (within < MAX_MANTISSA_DIGITS)
            local = torch.where(in_slots, ARITH_SCI_MANTISSA_SIGN + within,
                                torch.full_like(within, self.group_width))   # else -> sink slot
            block = torch.full((B, self.group_width + 1), -1, dtype=torch.long, device=device)
            block = block.scatter(1, local, ar.expand(B, T))
            pos_blocks.append(block[:, : self.group_width])

        leaf16_m = torch.stack(m_cols, 1)                         # [B, max_operands]
        leaf16_e = torch.stack(e_cols, 1)
        pad = self.n_slots - self.max_operands                    # scratch slots stay 0
        leaf_m = torch.cat([leaf16_m, leaf16_m.new_zeros(B, pad)], 1)
        leaf_e = torch.cat([leaf16_e, leaf16_e.new_zeros(B, pad)], 1)
        input_positions = torch.cat(pos_blocks, 1)                # [B, max_operands*group_width]
        return input_positions, leaf_m, leaf_e, num_operands


__all__ = ["ArithNumberExtractor", "tokenize_prompt"]
