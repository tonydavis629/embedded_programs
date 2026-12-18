"""Compiled in-graph SAT condition-span detection: ``input_ids`` -> per-condition spans.

The parallel SAT solver (:class:`ParallelSatSolver`) consumes ``(input_ids, span_starts,
span_ends)``, where the spans are produced out-of-graph by :func:`condition_spans` (string
matching + char/offset bookkeeping). This module moves that detection INTO the forward pass —
the SAT analog of the arithmetic :class:`ArithNumberExtractor` — so the deployable graph takes
ONLY ``input_ids`` (the hard-constraint: no Python parsing of the prompt).

It exploits the coordinate-grammar prompt's fixed shape (verified bit-identical to
``condition_spans``, 150/150 real SATBench rows). Each condition is a numbered line
``"\\n{i}. {text}."``; with the tokenizer's digit-per-token numbering:

* **anchor** — the user header token ``"Conditions"`` (distinct from the system prompt's lower-
  case "Example conditions"); only boundaries AFTER its last occurrence count, excluding the
  in-instruction examples.
* **start** of condition k — a digit token preceded by a newline, past the anchor (the line-
  initial ``{i}`` numbering; multi-digit numbers naturally yield one start at the first digit).
* **end** of condition k — the last ``.`` token before the next start (or before ``<|im_end|>``
  for the final condition), i.e. the sentence-terminating period.

All baked ids are vocabulary facts (asserted at build). The per-condition loop is a bounded
unroll over ``m_max`` slots (like the DPLL unroll), using only cumsum / masked reduce / compare,
so the whole stack stays ONNX-exportable.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.core.token_facts import build_digit_lut, digit_mask_value


def _single_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not a single token: {ids}")
    return int(ids[0])


def _turn_end_id(tokenizer) -> int:
    """Token the chat template appends to CLOSE a user turn (Qwen ``<|im_end|>`` / Gemma
    ``<end_of_turn>``). The condition list lives in the user turn, so this bounds the final
    condition. Derived from the rendered template — not ``convert_tokens_to_ids``, which is
    unreliable for Gemma's control tokens (returns unk) — as the last non-newline token of a
    turn-closed dummy message."""
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}], tokenize=True, add_generation_prompt=False)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    while isinstance(ids[0], (list, tuple)):
        ids = ids[0]                                            # unwrap any batch nesting
    ids = [int(t) for t in ids]
    newline = tokenizer.encode("\n", add_special_tokens=False)[-1]
    j = len(ids) - 1
    while j >= 0 and ids[j] == newline:                        # skip trailing newline(s)
        j -= 1
    return ids[j]


class SatConditionSpans(nn.Module):
    """``input_ids[B,T]`` -> ``(span_starts[B,M], span_ends[B,M])`` (inclusive, ``-1`` pad).

    Parameter-free, all-tensor, ONNX-exportable; baked token ids (newline / ``.`` / ``Conditions``
    / user-turn-end) are the only construction-time input. ``M = m_max`` condition slots.
    """

    def __init__(self, tokenizer, *, m_max: int = 60) -> None:
        super().__init__()
        self.m_max = int(m_max)
        # Digit detection via a shared LUT (token id -> value): family-agnostic, since Gemma's
        # digit ids are single-token but scattered, so a contiguous-range check rejects them.
        self.register_buffer("digit_lut", build_digit_lut(tokenizer), persistent=False)
        self.newline_id = _single_id(tokenizer, "\n")
        self.dot_id = _single_id(tokenizer, ".")
        self.cond_id = _single_id(tokenizer, "Conditions")     # user header (capital C)
        self.turn_end_id = _turn_end_id(tokenizer)             # user-turn-end (<|im_end|> / <end_of_turn>)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor):
        ids = input_ids.long()
        B, T = ids.shape
        device = ids.device
        ar = torch.arange(T, device=device).view(1, T)
        zcol = torch.zeros(B, 1, dtype=torch.bool, device=device)

        is_digit, _ = digit_mask_value(self.digit_lut, ids)
        is_newline = ids == self.newline_id
        is_dot = ids == self.dot_id
        prev_newline = torch.cat([zcol, is_newline[:, :-1]], 1)

        # anchor = last position of the user "Conditions" header; -1 if absent.
        cond_pos = torch.where(ids == self.cond_id, ar, torch.full_like(ar, -1))
        anchor = cond_pos.max(dim=1).values                            # [B]
        after_anchor = ar > anchor.view(B, 1)

        start_mask = is_digit & prev_newline & after_anchor            # [B,T] line-initial numbering
        rank = torch.cumsum(start_mask.long(), 1)                      # 1-indexed start rank at each start
        # first user-turn-end past the anchor bounds the last condition.
        imend_after = (ids == self.turn_end_id) & after_anchor
        imend_pos = torch.where(imend_after, ar, torch.full_like(ar, T)).min(dim=1).values  # [B]

        neg = torch.full((B,), -1, dtype=torch.long, device=device)
        starts_cols, ends_cols = [], []
        for k in range(self.m_max):
            ind = start_mask & (rank == (k + 1))                       # the k-th start (one-hot per row)
            present = ind.any(1)
            start_k = (ar * ind.long()).sum(1)                         # [B]
            ind1 = start_mask & (rank == (k + 2))                      # the (k+1)-th start
            present1 = ind1.any(1)
            start_k1 = (ar * ind1.long()).sum(1)
            boundary = torch.where(present1, start_k1, imend_pos)      # [B]
            # last '.' in [start_k, boundary) = the sentence-terminating period
            dot_in = is_dot & (ar >= start_k.view(B, 1)) & (ar < boundary.view(B, 1))
            end_k = torch.where(dot_in.any(1), (ar * dot_in.long()).max(1).values, start_k)
            starts_cols.append(torch.where(present, start_k, neg))
            ends_cols.append(torch.where(present, end_k, neg))
        return torch.stack(starts_cols, 1), torch.stack(ends_cols, 1)


__all__ = ["SatConditionSpans"]
