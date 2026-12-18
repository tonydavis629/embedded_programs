"""Learned read of IMPLICIT operands — scaling words that carry a value but no digit.

A word problem can name an operand with language instead of a numeral: "she *doubles* the
count", "cut it in *half*", "*triple* that amount". The deterministic
:class:`~embedded_programs.gsm8k.program.number_extractor.ArithNumberExtractor`
only makes a leaf where there is a literal digit run, so these operands are invisible to the
single-pass reader — there is simply no slot to bind a "×2" to. This module supplies that
missing affordance.

The value is **not** hard-coded. The base LLM already understands that "double" means a factor
of two (the autoregressive CoT model writes the ``2`` itself), so the value is *read out of the
LLM's hidden states* by a small learned adapter — the repo's thesis (wire NL understanding into
the symbolic solver through a learned adapter), applied to implied operands:

* ``n_implicit`` learned **queries** cross-attend over the prompt's token hidden states. Each
  query learns to land on a scaling phrase if one is present (robust to however the phrase is
  tokenized — ``"double" -> [' double']`` but ``"doubles" -> ['d','oubles']`` — because it reads
  the *representation*, not token ids).
* a **presence** head says whether that query found a real implied operand (so a problem with no
  scaling word contributes none), and
* a **magnitude** head reads the implied integer ``2/3/4/…`` off the attended summary (single
  digit; the binding head separately chooses × vs ÷, so "double" and "half" share magnitude 2).

Only the *magnitude class* and *presence* are supervised (from a handful of word-operand
examples); the queries, attention and the mapping from representation→value are learned. The
module is plain tensor ops (manual masked attention), so it stays in the single forward pass and
exports to ONNX alongside the rest of the parallel graph.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.gsm8k.program.arithmetic_solver import canonicalize


class ImplicitOperandReader(nn.Module):
    """``token_hidden[B,T,H]`` + mask -> up to ``n_implicit`` implied operands.

    Returns per candidate: an attended representation (a leaf rep for the binding head), a
    presence logit, and a 10-way magnitude-digit logit. Parameter-light, all-tensor, ONNX-able.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        n_implicit: int = 3,
        n_heads: int = 4,
        d: int = 384,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_implicit = int(n_implicit)
        self.n_heads = int(n_heads)
        assert hidden_size % n_heads == 0, "hidden_size must divide n_heads"
        self.head_dim = hidden_size // n_heads

        # one learned query per implicit-operand candidate; q/k/v projections for attention.
        self.queries = nn.Parameter(torch.randn(self.n_implicit, hidden_size) * 0.02)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

        # presence gate + magnitude (single digit 0..9) read off the attended summary.
        self.summary = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, d), nn.GELU())
        self.presence = nn.Linear(d, 1)
        self.digit = nn.Linear(d, 10)

    def forward(self, token_hidden: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        """-> ``{rep[B,n_implicit,H], presence[B,n_implicit], digit[B,n_implicit,10]}``."""
        B, T, H = token_hidden.shape
        nq, nh, hd = self.n_implicit, self.n_heads, self.head_dim

        q = self.queries.unsqueeze(0).expand(B, nq, H)                 # [B,nq,H]
        q = self.q_proj(q).reshape(B, nq, nh, hd).transpose(1, 2)      # [B,nh,nq,hd]
        k = self.k_proj(token_hidden).reshape(B, T, nh, hd).transpose(1, 2)   # [B,nh,T,hd]
        v = self.v_proj(token_hidden).reshape(B, T, nh, hd).transpose(1, 2)   # [B,nh,T,hd]

        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)            # [B,nh,nq,T]
        mask = attention_mask.to(torch.bool).view(B, 1, 1, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(B, nq, H)            # [B,nq,H]
        rep = self.o_proj(ctx)

        s = self.summary(rep)                                         # [B,nq,d]
        return {
            "rep": rep,                                              # leaf rep for the binding head
            "presence": self.presence(s).squeeze(-1),               # [B,nq] logit
            "digit": self.digit(s),                                 # [B,nq,10]
        }

    @staticmethod
    def decode(out: dict, *, presence_threshold: float = 0.5):
        """-> ``(present[B,nq] bool, m[B,nq], e[B,nq])``; magnitude is a single canonical digit."""
        present = torch.sigmoid(out["presence"]) > presence_threshold
        mant = out["digit"].argmax(-1)                               # [B,nq] in 0..9
        e = torch.zeros_like(mant)
        m, e = canonicalize(mant, e)
        return present, m, e

    def loss(self, out: dict, present_target: torch.Tensor, digit_target: torch.Tensor) -> dict:
        """Presence BCE (all candidates) + magnitude CE (present candidates only).

        ``present_target[B,nq]`` in {0,1}; ``digit_target[B,nq]`` in 0..9 (ignored where absent).
        """
        pres_loss = F.binary_cross_entropy_with_logits(
            out["presence"], present_target.to(out["presence"].dtype))
        pmask = present_target.to(out["digit"].dtype)
        dig_nll = F.cross_entropy(
            out["digit"].reshape(-1, 10), digit_target.reshape(-1).clamp(0, 9),
            reduction="none").reshape(present_target.shape)
        dig_loss = (dig_nll * pmask).sum() / pmask.sum().clamp_min(1.0)
        return {"presence": pres_loss, "digit": dig_loss, "total": pres_loss + dig_loss}


__all__ = ["ImplicitOperandReader"]
