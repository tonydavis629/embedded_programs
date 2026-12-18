"""Soft (MLE) DPLL clause-evaluation core — the one-hot corner is exact hard ``_clause_state``.

The DPLL solver splits into an *evaluation* layer (``_clause_state`` / ``_simplify``: is a clause
satisfied / conflicting / unit under an assignment?) and a *search* layer (branch select, DFS
stack, backtrack). The evaluation layer is cleanly multilinear and vertex-exact; the search layer
is NOT (exact soft "exists a satisfying assignment" is a sum over the 2^n cube — model counting,
#P-hard). So we soften only **evaluation**: this module mirrors ``DPLL._clause_state`` as the
multilinear extension over a *soft* per-variable assignment ``a[B,N,3] = P(x = -1 / unassigned /
+1)``, built entirely from :mod:`embedded_programs.core.soft_logic`. The DPLL *search*
(``dpll.py``) is reused untouched.

Vertex-exactness (one-hot ``a`` => every field equals the hard ``_clause_state`` boolean exactly)
is asserted in ``tests/sat/test_dpll_soft_eval.py``. Search stays hard, so this never
claims a soft "satisfiable" verdict — only a soft *evaluation* of a given (soft) assignment.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from embedded_programs.core.soft_logic import (
    exactly_one,
    p_all,
    p_and,
    p_any,
    p_not,
    p_or,
    p_where,
    pick_one,
)


def assignment_to_soft(assignment: torch.Tensor) -> torch.Tensor:
    """Int assignment ``[B,N]`` in ``{-1,0,+1}`` -> one-hot 3-state ``a[B,N,3]`` = P(x = -1 / 0 / +1).

    This is the simplex-vertex corner: feeding the result to :class:`SoftClauseState` reproduces
    ``DPLL._clause_state`` exactly."""
    a = torch.zeros(*assignment.shape, 3, dtype=torch.float32, device=assignment.device)
    a[..., 0] = (assignment == -1).float()
    a[..., 1] = (assignment == 0).float()
    a[..., 2] = (assignment == 1).float()
    return a


def clause_eval(
    lit_satisfied: torch.Tensor,
    lit_unassigned: torch.Tensor,
    clause_active: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-clause + per-problem soft states from per-literal probabilities (single source of truth).

    ``lit_satisfied`` / ``lit_unassigned`` are ``[B,M,K]`` literal-true / literal-unassigned probs
    (0 on invalid literal slots); ``clause_active`` is the hard ``[B,M]`` {0,1} clause-slot mask.
    This is the *independent-Bernoulli literal interface*: each per-literal probability is its own
    belief, so the products below share no wires and every formula is the exact multilinear
    extension of the matching ``_clause_state`` boolean *relative to this interface* (the SAT
    guarded eval / ``sat_count`` consumers, where per-slot clause beliefs are independent).
    For beliefs over per-variable *assignments* — where sat/unassigned of one literal share a
    simplex — use :func:`clause_eval_assignment` instead.

    * ``clause_satisfied`` = OR over literals (``p_any``)
    * ``clause_conflict``  = active AND unsatisfied AND no literal unassigned
    * ``unit_clause``      = active AND unsatisfied AND exactly one literal unassigned
    * ``all_satisfied``    = AND over clauses of (satisfied OR inactive)
    """
    clause_satisfied = clause_active * p_any(lit_satisfied, dim=-1)
    no_unassigned = p_all(p_not(lit_unassigned), dim=-1)                  # ~(any literal unassigned)
    clause_conflict = clause_active * p_and(p_not(clause_satisfied), no_unassigned)
    unit_clause = clause_active * p_and(p_not(clause_satisfied), exactly_one(lit_unassigned, dim=-1))
    any_conflict = p_any(clause_conflict, dim=-1)
    all_satisfied = p_all(p_or(clause_satisfied, p_not(clause_active)), dim=-1)
    return {
        "clause_satisfied": clause_satisfied,
        "clause_conflict": clause_conflict,
        "unit_clause": unit_clause,
        "any_conflict": any_conflict,
        "all_satisfied": all_satisfied,
    }


def clause_eval_assignment(
    lit_satisfied: torch.Tensor,
    lit_unassigned: torch.Tensor,
    lit_falsified: torch.Tensor,
    clause_active: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Clause states for the *per-variable assignment* interface (3-state beliefs).

    Here one literal's sat / unassigned / falsified probabilities are three coordinates of the
    SAME variable simplex, so ``clause_eval``'s independent-Bernoulli products would multiply
    factors that share a wire (e.g. its conflict ``(1-sat)(1-unassigned)`` gives 4/9 instead of
    1/3 on a uniform single-literal clause). The exact multilinear forms read each variable's
    simplex exactly once per product term:

    * ``clause_conflict`` = active AND every literal falsified (``p_all`` over ``lit_falsified``;
      invalid slots must carry falsified = 1)
    * ``unit_clause``     = active AND one literal unassigned while all others are falsified
      (``pick_one``)

    Exact per clause when a clause's literals reference distinct variables (standard CNF);
    always vertex-exact. The problem-level aggregates multiply per-clause terms, so they are
    exact only when clauses share no variables (T7 decomposability); on shared variables they
    are a product-measure approximation — the model-counting boundary that keeps DPLL *search*
    hard (see module docstring).
    """
    clause_satisfied = clause_active * p_any(lit_satisfied, dim=-1)
    clause_conflict = clause_active * p_all(lit_falsified, dim=-1)
    unit_clause = clause_active * pick_one(lit_unassigned, lit_falsified, dim=-1)
    any_conflict = p_any(clause_conflict, dim=-1)
    all_satisfied = p_all(p_or(clause_satisfied, p_not(clause_active)), dim=-1)
    return {
        "clause_satisfied": clause_satisfied,
        "clause_conflict": clause_conflict,
        "unit_clause": unit_clause,
        "any_conflict": any_conflict,
        "all_satisfied": all_satisfied,
    }


@dataclass
class SoftClauseState:
    """MLE soft analog of ``DPLL._clause_state`` over a soft 3-state assignment ``a[B,N,3]``.

    One-hot ``a`` (built by :func:`assignment_to_soft`) makes every field equal the hard
    ``_clause_state`` boolean exactly; dense ``a`` marginalizes over assignment uncertainty:
    exactly at the per-literal and per-clause level (distinct variables within a clause), and
    as a product-measure approximation for ``any_conflict`` / ``all_satisfied`` when clauses
    share variables (see :func:`clause_eval_assignment`). Only *evaluation* is softened —
    search/branch/backtrack stay hard."""

    lit_satisfied: torch.Tensor      # [B,M,K] P(literal true)
    lit_unassigned: torch.Tensor     # [B,M,K] P(literal's variable unassigned)
    clause_active: torch.Tensor      # [B,M] structural {0,1}
    clause_satisfied: torch.Tensor   # [B,M]
    clause_conflict: torch.Tensor    # [B,M]
    unit_clause: torch.Tensor        # [B,M]
    any_conflict: torch.Tensor       # [B]
    all_satisfied: torch.Tensor      # [B]

    @classmethod
    def from_assignment(
        cls,
        clauses: torch.Tensor,
        a: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
    ) -> "SoftClauseState":
        """``clauses`` ``[B,M,K]`` signed-literal CNF (0 = padding), ``a`` ``[B,N,3]`` soft assignment.

        Mirrors ``_clause_state``: structural masks (clause-active, literal-valid) are hard {0,1}
        (CNF shape, not part of the soft assignment); the per-literal true/unassigned probabilities
        are read from ``a`` and the verdict is composed by :func:`clause_eval`."""
        B, M, K = clauses.shape
        N = a.shape[1]
        device = clauses.device

        clause_active = (torch.arange(M, device=device).view(1, M) < n_clauses.view(B, 1)).float()
        lit_abs = clauses.abs()
        var_idx = (lit_abs - 1).clamp(min=0, max=N - 1)
        lit_valid = (
            clause_active.unsqueeze(-1).bool()
            & (lit_abs > 0)
            & (lit_abs <= n_vars.view(B, 1, 1))
        ).float()
        is_pos = (clauses > 0).float()

        # gather each literal's variable distribution -> [B,M,K,3] = P(x = -1 / unassigned / +1).
        av = a.gather(1, var_idx.reshape(B, M * K, 1).expand(B, M * K, 3)).reshape(B, M, K, 3)
        p_neg, p_unassigned, p_pos = av[..., 0], av[..., 1], av[..., 2]
        # literal true: positive literal needs x=+1, negative needs x=-1 (MLE select on the sign bit).
        lit_satisfied = lit_valid * p_where(is_pos, p_pos, p_neg)
        lit_unassigned = lit_valid * p_unassigned
        # literal falsified: the variable assigned *against* the sign; invalid slots contribute
        # the product identity 1 so padding never dilutes a conflict/unit product.
        lit_falsified = p_where(lit_valid, p_where(is_pos, p_neg, p_pos), torch.ones_like(p_pos))

        ev = clause_eval_assignment(lit_satisfied, lit_unassigned, lit_falsified, clause_active)
        return cls(lit_satisfied, lit_unassigned, clause_active, **ev)


__all__ = ["assignment_to_soft", "clause_eval", "clause_eval_assignment", "SoftClauseState"]
