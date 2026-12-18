"""Tokenizer-derived vocabulary facts shared by the in-graph detectors.

The prompt-only graphs detect numbers (:class:`ArithNumberExtractor`) and SAT condition spans
(:class:`SatConditionSpans`) straight from ``input_ids``; both must know which token ids are
decimal digits. Qwen3.5 numbers tokenize digit-by-digit with *contiguous* ids (``'0'..'9'`` ->
15..24), but Gemma's digit tokens are single-token yet *scattered* (236771, 236770, 236778, ...),
so a range check wrongly rejects them. A lookup buffer (token id -> digit value, ``-1`` elsewhere)
is family-agnostic and ONNX-exportable, and is the single source of truth for digit detection
across every detector.
"""
from __future__ import annotations

import torch


def last_token_id(tokenizer, text: str) -> int:
    """Last sub-token id of ``text`` (so a leading metaspace marker never shifts a digit's id)."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"{text!r} did not tokenize")
    return int(ids[-1])


def build_digit_lut(tokenizer) -> torch.Tensor:
    """``LongTensor[max_digit_id + 1]``: ``lut[token_id] = digit value 0..9`` (``-1`` for non-digits)."""
    digit_ids = [last_token_id(tokenizer, str(d)) for d in range(10)]
    lut = torch.full((max(digit_ids) + 1,), -1, dtype=torch.long)
    for value, tid in enumerate(digit_ids):
        lut[tid] = value
    return lut


def digit_mask_value(digit_lut: torch.Tensor, ids: torch.Tensor):
    """``(is_digit[bool], digit_val[long])`` for ``ids`` via the LUT; ``digit_val`` valid where ``is_digit``."""
    lut_size = digit_lut.shape[0]
    gathered = digit_lut[ids.clamp(0, lut_size - 1)]
    is_digit = (ids < lut_size) & (gathered >= 0)
    return is_digit, gathered.clamp(0, 9)


__all__ = ["last_token_id", "build_digit_lut", "digit_mask_value"]
