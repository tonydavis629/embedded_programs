"""Learned number reader: read each operand's exact value from its digit tokens' hidden states.

This replaces the deterministic value computation (``value_to_sci_components`` in the data
builder; the place-value lookup in ``ArithNumberExtractor``) with a *learned* read. An earlier
holistic variant (pool a number's span, decode the value) capped at ~0.63 exact because a
multi-digit value cannot be reconstructed reliably from one pooled vector. This reader instead
reads each digit token's hidden state on its own:

* The data pipeline records, per number, its mantissa digit-token positions in text order
  (most-significant first), in the fixed ``ARITH_SCI_DIGITS_PER_GROUP`` block layout
  ``[mantissa_sign, mantissa_digits x9, exp_sign, exp_digits x9]``.
* A shared classifier reads each mantissa digit token's hidden state to its digit ``0..9``.
  The digits are folded most-significant-first into the surface mantissa integer ``M``.
* A small head reads a base-10 exponent ``E`` and the sign off a pooled summary (this absorbs
  a decimal point or a scientific suffix, and is ``0`` for plain integers).
* The value ``sign * M * 10**E`` is canonicalized at readout (a value-preserving normalization,
  not a parser).

Reading the digit off the hidden state, rather than the token id, is what makes it robust to
number formats: the digits of ``1,200`` or ``43e2`` are read wherever they sit, and a
spelled-out value is read from the representation the model already computed. Ground-truth
values (and the digit-token ids) are used only as the training target.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.gsm8k.program.arithmetic_solver import canonicalize
from embedded_programs.core.token_facts import build_digit_lut
from embedded_programs.compilers.arithmetic import (
    ARITH_SCI_DIGITS_PER_GROUP,
    ARITH_SCI_MANTISSA_SIGN,
    MAX_MANTISSA_DIGITS,
)

E_LO, E_HI = -18, 18
N_E = E_HI - E_LO + 1
_POW10_MAX = 18


class NeuralNumberValueReader(nn.Module):
    """``token_hidden`` + number digit-token positions -> per-number ``(m, e)`` value reads."""

    def __init__(
        self,
        hidden_size: int,
        tokenizer,
        *,
        n_groups: int = 16,
        group_width: int = ARITH_SCI_DIGITS_PER_GROUP,
        mant_offset: int = ARITH_SCI_MANTISSA_SIGN,   # mantissa digit slots start here within a block
        n_mant: int = MAX_MANTISSA_DIGITS,
        d: int = 384,
    ) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.group_width = int(group_width)
        self.mant_offset = int(mant_offset)
        self.n_mant = int(n_mant)
        # per-position digit classifier (shared across all digit slots).
        self.digit = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, d), nn.GELU(), nn.Linear(d, 10))
        # sign + base-10 exponent read off a pooled summary of the number's digit hiddens.
        self.summary = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, d), nn.GELU())
        self.sign = nn.Linear(d, 2)
        self.exp = nn.Linear(d, N_E)
        # digit token id -> value, for building the per-slot training target (supervision only).
        self.register_buffer("digit_lut", build_digit_lut(tokenizer), persistent=False)
        self.register_buffer(
            "pow10", torch.tensor([10 ** k for k in range(_POW10_MAX + 1)], dtype=torch.long),
            persistent=False)

    def _mant_positions(self, input_positions: torch.Tensor) -> torch.Tensor:
        """``input_positions[B, G*W]`` -> the mantissa digit-token positions ``[B, G, n_mant]``."""
        B = input_positions.shape[0]
        pos = input_positions[:, : self.n_groups * self.group_width].reshape(
            B, self.n_groups, self.group_width)
        return pos[:, :, self.mant_offset: self.mant_offset + self.n_mant]      # [B, G, n_mant]

    def forward(self, token_hidden: torch.Tensor, input_positions: torch.Tensor) -> dict:
        B, T, H = token_hidden.shape
        G, M, W = self.n_groups, self.n_mant, self.group_width
        mant_pos = self._mant_positions(input_positions)                       # [B, G, M]
        valid = mant_pos >= 0
        safe = mant_pos.clamp(min=0, max=T - 1)
        flat = safe.reshape(B, G * M)
        hid = torch.gather(token_hidden, 1, flat.unsqueeze(-1).expand(B, G * M, H)).reshape(B, G, M, H)
        digit_logits = self.digit(hid)                                         # [B, G, M, 10]
        # sign/exponent read a pooled summary over the WHOLE number block (mantissa + exponent +
        # sign slots), so the exponent head sees a decimal point or a scientific suffix.
        block = input_positions[:, : G * W].reshape(B, G, W)
        bvalid = block >= 0
        bhid = torch.gather(token_hidden, 1, block.clamp(min=0, max=T - 1).reshape(B, G * W)
                            .unsqueeze(-1).expand(B, G * W, H)).reshape(B, G, W, H)
        bw = bvalid.unsqueeze(-1).to(bhid.dtype)
        summ = (bhid * bw).sum(2) / bw.sum(2).clamp_min(1.0)                    # [B, G, H]
        s = self.summary(summ)
        return {"digit": digit_logits, "sign": self.sign(s), "exp": self.exp(s), "valid": valid}

    def _fold(self, digits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Fold MSD-first digit slots ``[B,G,M]`` (valid mask) -> surface mantissa int ``[B,G]``."""
        m = torch.zeros(digits.shape[:2], dtype=torch.long, device=digits.device)
        for j in range(self.n_mant):
            d = digits[:, :, j]
            on = valid[:, :, j]
            m = torch.where(on, m * 10 + d, m)
        return m

    def decode(self, logits: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Argmax the reads -> exact ``(m[B,G], e[B,G])`` value (canonicalized)."""
        valid = logits["valid"]
        digits = logits["digit"].argmax(-1)                                    # [B,G,M]
        mant = self._fold(digits, valid)                                       # [B,G] surface mantissa
        sign = logits["sign"].argmax(-1)                                       # [B,G]
        e = logits["exp"].argmax(-1) + E_LO                                    # [B,G]
        m = torch.where(sign == 1, -mant, mant)
        return canonicalize(m, e)

    # ---- training target + loss (gold values are supervision only) ---------

    def _exp_target(self, surface_mant: torch.Tensor, leaf_m: torch.Tensor,
                    leaf_e: torch.Tensor) -> torch.Tensor:
        """Exponent CLASS INDEX so that ``canonicalize(surface_mant, e)`` reproduces the canonical
        value ``canonicalize(leaf_m, leaf_e)`` — the same ``(m, e)`` the proven in-graph extractor
        and :func:`canonicalize` produce. The surface digits and ``leaf_m`` share significant digits,
        so matching the canonical exponents requires ``e = leaf_e + tz(leaf_m) - tz(surface_mant)``,
        where ``tz`` is exactly the trailing-zero count :func:`canonicalize` folds out (reused here as
        the single source of truth rather than re-derived)."""
        _, tz_surf = canonicalize(surface_mant, torch.zeros_like(surface_mant))
        _, tz_leaf = canonicalize(leaf_m, torch.zeros_like(leaf_m))
        return (leaf_e + tz_leaf - tz_surf).clamp(E_LO, E_HI) - E_LO

    def value_ce(self, logits: dict, input_ids, input_positions, leaf_m, leaf_e, num_operands):
        """Per-digit CE (read each digit token off its hidden state) + sign/exponent CE."""
        B, T = input_ids.shape
        G, M = self.n_groups, self.n_mant
        valid = logits["valid"]                                                # [B,G,M]
        mant_pos = self._mant_positions(input_positions)
        safe = mant_pos.clamp(min=0, max=T - 1)
        tok = torch.gather(input_ids, 1, safe.reshape(B, G * M)).reshape(B, G, M)
        tgt_digit = self.digit_lut[tok.clamp(0, self.digit_lut.shape[0] - 1)].clamp(0, 9)  # [B,G,M]

        slot = torch.arange(G, device=input_ids.device).unsqueeze(0)
        real = slot < num_operands.unsqueeze(1)                                # [B,G]
        dmask = (valid & real.unsqueeze(-1)).float()
        digit_nll = F.cross_entropy(
            logits["digit"].reshape(B * G * M, 10), tgt_digit.reshape(B * G * M),
            reduction="none").reshape(B, G, M)
        loss = (digit_nll * dmask).sum() / dmask.sum().clamp_min(1.0)

        surface_mant = self._fold(tgt_digit, valid)                            # gold surface mantissa
        exp_t = self._exp_target(surface_mant, leaf_m[:, :G], leaf_e[:, :G])
        sign_t = (leaf_m[:, :G] < 0).long()
        rf = real.float()
        denom = rf.sum().clamp_min(1.0)
        sign_nll = F.cross_entropy(logits["sign"].reshape(B * G, 2), sign_t.reshape(B * G), reduction="none")
        exp_nll = F.cross_entropy(logits["exp"].reshape(B * G, N_E), exp_t.reshape(B * G), reduction="none")
        loss = loss + (sign_nll.reshape(B, G) * rf).sum() / denom + (exp_nll.reshape(B, G) * rf).sum() / denom
        return loss


__all__ = ["NeuralNumberValueReader", "E_LO", "E_HI", "N_E"]
