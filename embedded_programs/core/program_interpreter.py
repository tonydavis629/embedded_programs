"""Shared base for in-graph, parameter-free program interpreters.

A program interpreter consumes a model's generated **token IDs** and produces a
compiled solver's discrete input tensors with deterministic ``torch`` ops — no
CPython string/regex logic in the inference path. The only string work is a
one-time ``token id -> bytes`` table built from the tokenizer at construction.

Why byte level. BPE tokenizers segment a flush-left line grammar inconsistently
(keywords split across tokens, multi-digit numbers split per digit). Matching at
the token level is brittle. Instead we reconstruct the exact byte stream the
text would have (per-token ``decode`` is verified faithful for ASCII grammars)
and parse the bytes with vectorized deterministic ops.

This base owns the parts common to every line-oriented integer grammar:

* the ``token id -> bytes`` table,
* ``_reconstruct_bytes`` (token ids -> contiguous program byte stream),
* ``_split_lines`` (byte stream -> ``[B, lines, line_bytes]``),
* ``_parse_int_lines`` (a vectorized column FSM that classifies each line by its
  first content byte and extracts up to ``max_runs`` signed integer runs).

Subclasses add grammar-specific detection (e.g. operator keywords) and the
``_assemble`` step that maps parsed fields onto their solver's ABI.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

# ---- byte constants ---------------------------------------------------------
NL = 10
SPACE = 32
MINUS = 45
D0, D9 = 48, 57
UC_A, UC_Z = 65, 90
LC_A, LC_Z = 97, 122


class ByteProgramInterpreter(nn.Module):
    """Token-ids -> bytes -> lines -> signed integer runs (no learnable params)."""

    def __init__(
        self,
        tokenizer,
        *,
        max_bytes_per_token: int = 32,
        max_program_bytes: int = 768,
        max_lines: int = 24,
        max_line_bytes: int = 80,
        cache_path: str | None = None,
    ) -> None:
        super().__init__()
        self.WB = int(max_bytes_per_token)
        self.LMAX = int(max_program_bytes)
        self.ML = int(max_lines)
        self.LW = int(max_line_bytes)
        self.eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
        self.pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else self.eos_id

        tok_bytes, tok_nbytes = self._build_byte_table(tokenizer, cache_path)
        # buffers so .to(device) moves them and they stay non-trainable
        self.register_buffer("tok_bytes", tok_bytes, persistent=False)      # [V, WB] long
        self.register_buffer("tok_nbytes", tok_nbytes, persistent=False)    # [V] long

    # ---- one-time table build (tokenizer -> per-token byte expansion) -------
    def _build_byte_table(self, tokenizer, cache_path):
        vocab = tokenizer.get_vocab()
        V = max(int(tokenizer.vocab_size), max(int(v) for v in vocab.values()) + 1)
        if cache_path and Path(cache_path).exists():
            blob = torch.load(cache_path)
            if int(blob["V"]) == V and int(blob["WB"]) == self.WB:
                return blob["tok_bytes"], blob["tok_nbytes"]

        special = set(int(i) for i in (tokenizer.all_special_ids or []))
        tok_bytes = torch.zeros(V, self.WB, dtype=torch.long)
        tok_nbytes = torch.zeros(V, dtype=torch.long)
        for tid in range(V):
            if tid in special:
                continue
            try:
                s = tokenizer.decode([tid])
            except Exception:
                continue
            raw = s.encode("utf-8")[: self.WB]
            n = len(raw)
            if n:
                tok_bytes[tid, :n] = torch.tensor(list(raw), dtype=torch.long)
                tok_nbytes[tid] = n
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"V": V, "WB": self.WB, "tok_bytes": tok_bytes, "tok_nbytes": tok_nbytes}, cache_path)
        return tok_bytes, tok_nbytes

    # ---- token ids -> contiguous program byte stream ------------------------
    def _reconstruct_bytes(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``ids`` [B,T] -> (prog_bytes [B,L] long, valid [B,L] bool)."""
        B, T = ids.shape
        device = ids.device
        ids = ids.clamp(min=0, max=self.tok_nbytes.shape[0] - 1)

        # keep tokens strictly before the first EOS, excluding pads
        eos_seen = (ids == self.eos_id).cumsum(1) > 0
        keep = (~eos_seen) & (ids != self.pad_id)               # [B,T]

        nb = self.tok_nbytes[ids]                                # [B,T]
        bt = self.tok_bytes[ids]                                 # [B,T,WB]
        col = torch.arange(self.WB, device=device).view(1, 1, -1)
        byte_valid = (col < nb.unsqueeze(-1)) & keep.unsqueeze(-1)   # [B,T,WB]

        flat_b = bt.reshape(B, T * self.WB)
        flat_v = byte_valid.reshape(B, T * self.WB)
        pos = flat_v.cumsum(1) - 1                               # dest index among valid
        total = int(flat_v.sum(1).max().item()) if B else 0
        L = max(1, min(total, self.LMAX))
        sel = flat_v & (pos < L)
        dest = torch.where(sel, pos, torch.full_like(pos, L))    # dump invalid into col L
        out = torch.zeros(B, L + 1, dtype=torch.long, device=device)
        out.scatter_(1, dest, flat_b)
        prog = out[:, :L]
        valid = torch.zeros(B, L + 1, dtype=torch.bool, device=device)
        valid.scatter_(1, dest, sel)
        return prog, valid[:, :L]

    # ---- scope parsing to a block marker ------------------------------------
    def _marker_end_byte(self, prog: torch.Tensor, valid: torch.Tensor, marker: torch.Tensor) -> torch.Tensor:
        B, L = prog.shape
        m = int(marker.numel())
        device = prog.device
        if L < m:
            return torch.full((B,), -1, dtype=torch.long, device=device)
        n_win = L - m + 1
        match = torch.ones(B, n_win, dtype=torch.bool, device=device)
        for k in range(m):
            match &= (prog[:, k:k + n_win] == int(marker[k])) & valid[:, k:k + n_win]
        win = torch.arange(n_win, device=device).view(1, -1)
        last_start = torch.where(match, win, torch.full_like(win, -1)).max(dim=1).values
        return torch.where(last_start >= 0, last_start + m, torch.full_like(last_start, -1))

    def _scope_after_marker(
        self, prog: torch.Tensor, valid: torch.Tensor, marker: torch.Tensor
    ) -> torch.Tensor:
        """Invalidate bytes before the LAST occurrence of ``marker``.

        ``marker`` is a 1-D byte tensor (e.g. ``b"<ARITH_PROGRAM>"``). This lets
        the model emit free-form reasoning *before* the program block without
        corrupting the parse. It is a strict no-op when the marker is absent or
        already at the stream start, so a program-only generation parses
        byte-identically to the un-scoped path.
        """
        B, L = prog.shape
        m = int(marker.numel())
        if L < m:
            return valid
        device = prog.device
        n_win = L - m + 1
        match = torch.ones(B, n_win, dtype=torch.bool, device=device)
        for k in range(m):
            match &= (prog[:, k:k + n_win] == int(marker[k])) & valid[:, k:k + n_win]
        win = torch.arange(n_win, device=device).view(1, -1)
        last = torch.where(match, win, torch.full_like(win, -1)).max(dim=1).values  # [B]
        has = last >= 0
        idx = torch.arange(L, device=device).view(1, -1)
        before = (idx < last.view(-1, 1)) & has.view(-1, 1)
        return valid & ~before

    # ---- byte stream -> [B, lines, line_bytes] ------------------------------
    def _split_lines(self, prog: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, L = prog.shape
        device = prog.device
        is_nl = (prog == NL) & valid
        idx = torch.arange(L, device=device).view(1, -1).expand(B, -1)
        line_id = (is_nl.cumsum(1) - is_nl.long())               # [B,L]
        nl_idx = torch.where(is_nl, idx, torch.full_like(idx, -1))
        prev_nl = torch.cummax(nl_idx, dim=1).values             # last newline at/-before i
        col = idx - prev_nl - 1                                   # 0-based col within line
        place = valid & (~is_nl) & (col < self.LW) & (line_id < self.ML)
        flat_dest = (line_id.clamp(0, self.ML - 1) * self.LW + col.clamp(0, self.LW - 1))
        flat_dest = torch.where(place, flat_dest, torch.full_like(flat_dest, self.ML * self.LW))
        lines_flat = torch.zeros(B, self.ML * self.LW + 1, dtype=torch.long, device=device)
        lines_flat.scatter_(1, flat_dest, prog)
        return lines_flat[:, : self.ML * self.LW].view(B, self.ML, self.LW)

    # ---- per-line field extraction (vectorized column FSM) ------------------
    def _parse_int_lines(
        self,
        lines: torch.Tensor,
        *,
        kind_byte_map: dict[int, int],
        max_runs: int,
    ) -> dict:
        """Classify each line and extract up to ``max_runs`` signed integer runs.

        Returns per-line ``[B, ML]`` tensors ``kind`` (0 = other, else the value
        from ``kind_byte_map`` keyed on the first non-space byte) and
        ``run_count``; plus ``[B, ML, max_runs]`` ``run_val`` (magnitude),
        ``run_sign`` (+1/-1), and ``run_alpha`` (the last alpha byte seen before
        the run began, useful for ref-kind disambiguation).
        """
        B = lines.shape[0]
        device = lines.device
        shape = (B, self.ML)
        z = lambda: torch.zeros(shape, dtype=torch.long, device=device)
        bF = lambda v=False: torch.full(shape, v, dtype=torch.bool, device=device)

        kind = z()
        kind_set = bF()
        cur_active = bF()
        cur_val = z()
        cur_sign = torch.ones(shape, dtype=torch.long, device=device)
        cur_alpha = z()
        pending_minus = bF()
        last_alpha = z()
        run_count = z()
        run_val = torch.zeros(B, self.ML, max_runs, dtype=torch.long, device=device)
        run_sign = torch.ones(B, self.ML, max_runs, dtype=torch.long, device=device)
        run_alpha = torch.zeros(B, self.ML, max_runs, dtype=torch.long, device=device)

        for c in range(self.LW):
            b = lines[:, :, c]
            nonzero = b != 0
            is_space = b == SPACE
            is_digit = (b >= D0) & (b <= D9)
            is_minus = b == MINUS
            is_alpha = ((b >= UC_A) & (b <= UC_Z)) | ((b >= LC_A) & (b <= LC_Z))

            # line kind from first non-space content byte
            first_content = (~kind_set) & nonzero & (~is_space)
            for byte_val, kind_val in kind_byte_map.items():
                kind = torch.where(first_content & (b == byte_val), torch.full_like(kind, kind_val), kind)
            kind_set = kind_set | first_content

            start_run = is_digit & (~cur_active)
            cont_run = is_digit & cur_active
            new_sign = torch.where(pending_minus, torch.full_like(cur_sign, -1), torch.ones_like(cur_sign))
            cur_val = torch.where(start_run, b - D0, torch.where(cont_run, cur_val * 10 + (b - D0), cur_val))
            cur_sign = torch.where(start_run, new_sign, cur_sign)
            cur_alpha = torch.where(start_run, last_alpha, cur_alpha)

            finalize = (~is_digit) & cur_active
            slot = run_count.clamp(max=max_runs - 1)
            oh = torch.nn.functional.one_hot(slot, max_runs).bool() & finalize.unsqueeze(-1)
            run_val = torch.where(oh, cur_val.unsqueeze(-1), run_val)
            run_sign = torch.where(oh, cur_sign.unsqueeze(-1), run_sign)
            run_alpha = torch.where(oh, cur_alpha.unsqueeze(-1), run_alpha)
            run_count = run_count + finalize.long()

            cur_active = is_digit
            pending_minus = is_minus
            last_alpha = torch.where(is_alpha, b, last_alpha)

        return {
            "kind": kind,
            "run_count": run_count,
            "run_val": run_val,
            "run_sign": run_sign,
            "run_alpha": run_alpha,
        }


__all__ = ["ByteProgramInterpreter"]
