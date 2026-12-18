"""In-graph, parameter-free interpreter for the COORDINATE SAT grammar.

Where :class:`SatCnfInterpreter` reads pre-assigned variable numbers, this reads
the variable's *semantic atom signature* and assigns the canonical first-appearance
numbering itself — in-graph, with deterministic tensor ops. This moves the global
symbol-table burden off the LM (the diagnosed large-problem binding bottleneck):
the LM only transcribes each atom's coordinates locally, and identical coordinates
become the same variable *by construction*.

Grammar (flush-left lines):

    <SAT_PROGRAM>
    CLAUSE -1.3.2 1.1.1
    ...
    </SAT_PROGRAM>

Each ``CLAUSE`` line lists literals separated by spaces; each literal is an atom
``[-]c0.c1.c2`` of exactly ``COORD_W`` (=3) 1-based coordinates (absent axes are
0), the leading ``-`` marking negation. The byte FSM extracts the flat run of
signed integers per line; we group them in 3s into atoms (sign carried by the
first coord), encode each atom's ``(c0,c1,c2)`` as a key, number distinct keys
``1..V`` in first-appearance order, and emit DPLL's ``clauses/n_vars/n_clauses``.
"""
from __future__ import annotations

import torch

from embedded_programs.core.program_interpreter import ByteProgramInterpreter
from embedded_programs.sat.reader.scratchpad import COORD_W

_C = ord("C")            # CLAUSE lines begin with 'C'
_K_CLAUSE = 1
_KIND_BYTES = {_C: _K_CLAUSE}
_COORD_BASE = 128        # key = c0*B^2 + c1*B + c2 ; coords are small (<=~7) but clamp for safety


class SatCoordInterpreter(ByteProgramInterpreter):
    """Token-ids (coordinate grammar) -> DPLL CNF register ABI (no learnable params)."""

    def __init__(
        self,
        tokenizer,
        *,
        n_max: int = 90,
        m_max: int = 50,
        k_max: int = 9,
        max_bytes_per_token: int = 32,
        max_program_bytes: int = 8192,
        max_lines: int = 64,
        max_line_bytes: int = 192,
        cache_path: str | None = None,
    ) -> None:
        super().__init__(
            tokenizer,
            max_bytes_per_token=max_bytes_per_token,
            max_program_bytes=max_program_bytes,
            max_lines=max_lines,
            max_line_bytes=max_line_bytes,
            cache_path=cache_path,
        )
        self.n_max = int(n_max)
        self.m_max = int(m_max)
        self.k_max = int(k_max)
        self.coord_w = int(COORD_W)
        self.max_runs = self.k_max * self.coord_w
        self.register_buffer(
            "prog_marker", torch.tensor(list(b"<SAT_PROGRAM>"), dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "close_marker", torch.tensor(list(b"</SAT_PROGRAM>"), dtype=torch.long), persistent=False
        )

    # ---- first-appearance numbering of atom keys (the only novel op) --------
    @staticmethod
    def _first_appearance_numbers(keys: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """``keys`` [B,A] (atom identity), ``present`` [B,A] -> ``vn`` [B,A] in 1..V.

        ``vn[i]`` is the 1-based rank of ``keys[i]``'s FIRST occurrence among present
        atoms (in flattened appearance order); absent atoms get 0.
        """
        B, A = keys.shape
        device = keys.device
        # absent atoms keyed to a sentinel that matches nothing real
        k = torch.where(present, keys, torch.full_like(keys, -1))
        eq = (k.unsqueeze(2) == k.unsqueeze(1)) & present.unsqueeze(2) & present.unsqueeze(1)  # [B,A,A]
        lower = torch.tril(torch.ones(A, A, dtype=torch.bool, device=device), diagonal=-1)      # j<i
        has_earlier = (eq & lower.unsqueeze(0)).any(dim=2)                                       # [B,A]
        first_occ = present & ~has_earlier                                                       # [B,A]
        rank = first_occ.long().cumsum(1)                                                        # rank at first-occ
        # vn[i] = rank of i's first occurrence = sum_j eq[i,j]*first_occ[j]*rank[j]
        contrib = (first_occ.long() * rank).unsqueeze(1)                                         # [B,1,A]
        vn = (eq.long() * contrib).sum(dim=2)                                                    # [B,A]
        return vn

    def _assemble(self, p: dict) -> dict:
        kind = p["kind"]
        B, ML = kind.shape
        device = kind.device
        N, M, Kc, W = self.n_max, self.m_max, self.k_max, self.coord_w
        run_count = p["run_count"]                                   # [B, ML]
        run_val = p["run_val"]                                       # [B, ML, max_runs]
        run_sign = p["run_sign"]                                     # [B, ML, max_runs]

        is_clause = (kind == _K_CLAUSE) & (run_count >= W)           # >=1 full atom

        # group runs into atoms of W coords; atom slot t uses runs [W*t, W*t+W)
        t_idx = torch.arange(Kc, device=device)
        base = (t_idx * W).view(1, 1, Kc)                            # [1,1,Kc] first-run index per atom
        coords = []
        for w in range(W):
            coords.append(torch.gather(run_val, 2, (base + w).expand(B, ML, Kc).clamp(max=self.max_runs - 1)))
        c0, c1, c2 = (coords + [torch.zeros_like(coords[0])] * (3 - W))[:3]
        sign = torch.gather(run_sign, 2, base.expand(B, ML, Kc).clamp(max=self.max_runs - 1))  # sign on coord 0
        cb = _COORD_BASE
        key = (c0.clamp(0, cb - 1) * cb + c1.clamp(0, cb - 1)) * cb + c2.clamp(0, cb - 1)       # [B,ML,Kc]

        # an atom slot is present if its full W coords lie within this line's run_count
        atom_present = is_clause.unsqueeze(-1) & (((t_idx + 1) * W).view(1, 1, Kc) <= run_count.unsqueeze(-1))

        # flatten atoms in appearance order (line-major, then slot) and number them
        A = ML * Kc
        vn = self._first_appearance_numbers(
            key.reshape(B, A), atom_present.reshape(B, A)
        ).reshape(B, ML, Kc)                                         # [B,ML,Kc] in 1..V
        lit = torch.where(atom_present, sign * vn, torch.zeros_like(vn))  # signed literal per slot

        # compact CLAUSE lines into clause rows (same scheme as SatCnfInterpreter)
        cidx = is_clause.long().cumsum(1) - is_clause.long()         # [B, ML]
        row_dest = torch.where(is_clause & (cidx < M), cidx, torch.full_like(cidx, M))
        clauses_full = torch.zeros(B, M + 1, Kc, dtype=torch.long, device=device)
        clauses_full.scatter_(1, row_dest.unsqueeze(-1).expand(B, ML, Kc), lit)
        clauses = clauses_full[:, :M, :]                             # [B, M, Kc]

        n_clauses_total = is_clause.sum(1)
        n_clauses = n_clauses_total.clamp(max=M)
        n_vars = clauses.abs().amax(dim=(1, 2)).clamp(min=0, max=N)

        # ---- validity ----
        valid = (n_clauses_total >= 1) & (n_clauses_total <= M)
        # every CLAUSE line's runs group cleanly into atoms within the K budget
        atoms_per_line = run_count // W
        runs_clean = ((run_count % W == 0) & (atoms_per_line <= Kc)) | (~is_clause)
        valid &= runs_clean.all(1)
        valid &= clauses.abs().amax(dim=(1, 2)) <= N

        # ---- sanitize invalid rows to a trivially-SAT sentinel ([[1]]) ----
        keep = valid.view(B, 1, 1)
        sentinel = torch.zeros(B, M, Kc, dtype=torch.long, device=device)
        sentinel[:, 0, 0] = 1
        clauses = torch.where(keep, clauses, sentinel)
        n_vars = torch.where(valid, n_vars.clamp(min=1), torch.ones_like(n_vars))
        n_clauses = torch.where(valid, n_clauses.clamp(min=1), torch.ones_like(n_clauses))
        return {"clauses": clauses, "n_vars": n_vars, "n_clauses": n_clauses, "valid": valid}

    # ---- splice-point locator (reused verbatim from the number grammar) -----
    @torch.no_grad()
    def program_token_counts(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Leading token count up to and including the last ``</SAT_PROGRAM>``."""
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        ids = token_ids.long().clamp(min=0, max=self.tok_nbytes.shape[0] - 1)
        T = ids.shape[1]
        eos_seen = (ids == self.eos_id).cumsum(1) > 0
        keep = (~eos_seen) & (ids != self.pad_id)
        cum = (self.tok_nbytes[ids] * keep).cumsum(1)
        prog, byte_valid = self._reconstruct_bytes(ids)
        end = self._marker_end_byte(prog, byte_valid, self.close_marker)
        cnt = (cum < end.view(-1, 1)).sum(1) + 1
        kept_len = keep.sum(1).clamp(min=1)
        return torch.where(end >= 0, cnt.clamp(max=T), kept_len)

    @torch.no_grad()
    def forward(self, token_ids: torch.Tensor) -> dict:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        prog, byte_valid = self._reconstruct_bytes(token_ids.long())
        byte_valid = self._scope_after_marker(prog, byte_valid, self.prog_marker)
        lines = self._split_lines(prog, byte_valid)
        fields = self._parse_int_lines(lines, kind_byte_map=_KIND_BYTES, max_runs=self.max_runs)
        return self._assemble(fields)


__all__ = ["SatCoordInterpreter"]
