"""Synthetic CNF generation that wraps SATBench's structured-core strategies.

We re-use ``embedded_programs/sat/data/_satbench/structured_cores.py``
(vendored from the SATBench repo, see that package's ``__init__.py``):
``build_structured_unsat_cnf`` produces an UNSAT formula via one of five
conflict patterns (cycle, frozen, exactly_one_blocked, full_block, xor_chain),
and ``build_structured_sat_from_unsat`` removes one core clause to flip it to
SAT. ``Glucose3`` (pysat) is the source of truth for the SAT/UNSAT label, so
we never depend on the bounded DPLL solver passing on a generated record.

The ``bucket`` knob picks ``(dims, num_clauses)`` ranges that cover the eval
distribution.  Eval ``normalized.jsonl`` has ``n_vars in [5,90]`` (mean 36),
``n_clauses in [4,50]`` (mean 21), ``k_max in [2,9]`` (almost all 3).  The
buckets below mirror that:

* ``small``: ``num_vars in [3, 12]``, ``num_clauses in [4, 8]``, ``k=3``.
* ``medium``: ``num_vars in [3, 36]``, ``num_clauses in [4, 25]``, ``k=3``.
* ``full``: ``num_vars in [3, 90]``, ``num_clauses in [4, 50]``, ``k_max=9``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from pysat.solvers import Glucose3

from embedded_programs.sat.data._satbench import build_structured_sat_from_unsat, build_structured_unsat_cnf


Bucket = Literal["small", "medium", "full"]
Strategy = Literal["cycle", "frozen", "exactly_one_blocked", "full_block", "xor_chain"]
_STRATEGIES: tuple[Strategy, ...] = (
    "cycle",
    "frozen",
    "exactly_one_blocked",
    "full_block",
    "xor_chain",
)


@dataclass(frozen=True)
class CnfBounds:
    n_vars_min: int
    n_vars_max: int
    n_clauses_min: int
    n_clauses_max: int
    max_clause_len: int


_BUCKETS: dict[Bucket, CnfBounds] = {
    "small": CnfBounds(3, 12, 4, 8, 3),
    "medium": CnfBounds(3, 36, 4, 25, 3),
    "full": CnfBounds(3, 90, 4, 50, 9),
}


def bucket_bounds(bucket: Bucket) -> CnfBounds:
    if bucket not in _BUCKETS:
        raise ValueError(f"unknown bucket: {bucket}")
    return _BUCKETS[bucket]


_ARITY_WEIGHTS: tuple[tuple[int, float], ...] = (
    (1, 0.013),
    (2, 0.142),
    (3, 0.845),
)


def _sample_arity(rng: random.Random) -> int:
    r = rng.random()
    cum = 0.0
    for arity, weight in _ARITY_WEIGHTS:
        cum += weight
        if r < cum:
            return arity
    return _ARITY_WEIGHTS[-1][0]


def _pick_dims(rng: random.Random, bounds: "CnfBounds") -> tuple[int, ...]:
    """Sample a ``dims`` tuple from the eval-target distribution.

    Eval has 1.3% 1-D / 14.2% 2-D / 84.5% 3-D records (see
    ``reports/qwen_sat_v7_v8_multidim_data_fix_2026_04_25.md``). We sample
    arity from that mix first and *then* pick per-axis sizes from biased
    ranges that match the eval shape distribution. ``n_vars = prod(dims)``
    flows from the chosen shape; ``bounds`` only clamps the final product.
    """
    nv_min = bounds.n_vars_min
    nv_max = bounds.n_vars_max

    arity = _sample_arity(rng)

    for _ in range(16):
        if arity == 1:
            n = rng.randint(max(3, nv_min), min(6, nv_max))
            if nv_min <= n <= nv_max:
                return (n,)
        elif arity == 2:
            a = rng.randint(3, 5)
            b = rng.randint(3, 5)
            n = a * b
            if nv_min <= n <= nv_max:
                return (a, b)
        else:
            a_hi = 5 if nv_max >= 90 else 4
            b_lo = 2 if nv_max <= 12 else 4
            a = rng.randint(3, a_hi)
            b = rng.randint(b_lo, 6)
            c = rng.randint(2, 3)
            n = a * b * c
            if nv_min <= n <= nv_max:
                return (a, b, c)

    # Fallback: gradually relax arity to whatever fits the bucket bounds.
    if arity >= 3:
        a, b, c = 3, 3, 2
        n = a * b * c
        if nv_min <= n <= nv_max:
            return (a, b, c)
    if arity >= 2:
        a, b = 3, 3
        n = a * b
        if nv_min <= n <= nv_max:
            return (a, b)
    n = max(nv_min, min(nv_max, 6))
    return (n,)


def _model_assignment(model: list[int]) -> dict[int, bool]:
    """Return a variable truth table from a Glucose model list."""
    return {abs(int(lit)): int(lit) > 0 for lit in model if int(lit) != 0}


def _non_tautological_clause(rng: random.Random, *, n_vars: int, length: int) -> list[int]:
    """Sample a non-tautological clause with distinct variables."""
    width = max(1, min(int(length), int(n_vars)))
    vars_ = rng.sample(range(1, int(n_vars) + 1), width)
    return [v if rng.random() < 0.5 else -v for v in vars_]


def _satisfied_clause_from_model(
    rng: random.Random,
    *,
    n_vars: int,
    length: int,
    assignment: dict[int, bool],
) -> list[int]:
    """Sample a non-tautological clause guaranteed true under ``assignment``."""
    clause = _non_tautological_clause(rng, n_vars=n_vars, length=length)
    if any((lit > 0) == assignment.get(abs(lit), False) for lit in clause):
        return clause
    pos = rng.randrange(len(clause))
    var = abs(clause[pos])
    clause[pos] = var if assignment.get(var, False) else -var
    return clause


def _add_long_clause_fillers(
    rng: random.Random,
    clauses: list[list[int]],
    *,
    n_vars: int,
    sat: bool,
    model: list[int] | None,
    max_total_clauses: int,
    max_clause_len: int,
) -> list[list[int]]:
    """Append label-preserving filler clauses with lengths in ``4..max_clause_len``."""
    if max_clause_len < 4 or n_vars < 4 or len(clauses) >= max_total_clauses:
        return clauses
    assignment = _model_assignment(model or [])
    room = max_total_clauses - len(clauses)
    filler_count = rng.randint(1, min(room, 8))
    out = [list(c) for c in clauses]
    for _ in range(filler_count):
        length = rng.randint(4, min(max_clause_len, n_vars))
        if sat:
            out.append(
                _satisfied_clause_from_model(
                    rng,
                    n_vars=n_vars,
                    length=length,
                    assignment=assignment,
                )
            )
        else:
            out.append(_non_tautological_clause(rng, n_vars=n_vars, length=length))
    return out


def _trim_or_fill_clauses(
    rng: random.Random,
    clauses: list[list[int]],
    *,
    n_vars: int,
    sat: bool,
    model: list[int] | None,
    target_clauses: int,
    max_clause_len: int,
) -> list[list[int]]:
    """Adjust generated clauses toward an exact count without changing SAT."""
    target = max(1, int(target_clauses))
    out = [list(c) for c in clauses[:target]]
    assignment = _model_assignment(model or [])
    while len(out) < target:
        length = rng.randint(1, max(1, min(max_clause_len, n_vars)))
        if sat:
            out.append(
                _satisfied_clause_from_model(
                    rng,
                    n_vars=n_vars,
                    length=length,
                    assignment=assignment,
                )
            )
        else:
            out.append(_non_tautological_clause(rng, n_vars=n_vars, length=length))
    return out


def sample_cnf(
    rng: random.Random,
    *,
    bucket: Bucket = "full",
    sat: bool | None = None,
    dims: tuple[int, ...] | None = None,
    target_clauses: int | None = None,
    max_clause_len: int | None = None,
    max_attempts: int = 12,
) -> tuple[list[list[int]], int, bool, tuple[int, ...]]:
    """Sample one CNF in the given bucket.

    Returns ``(clauses, n_vars, satisfiable, dims)``. ``Glucose3`` (a complete
    DPLL/CDCL solver) verifies the label, so the boolean is always trustworthy.
    ``dims`` is the row-major shape used to encode literal var_ids (see
    ``embedded_programs/sat/data/_satbench/cnf_utils.py``).
    """
    bounds = bucket_bounds(bucket)
    if sat is None:
        sat = rng.random() < 0.5

    last_err: Exception | None = None
    for _ in range(max_attempts):
        sampled_dims = tuple(int(d) for d in dims) if dims is not None else _pick_dims(rng, bounds)
        n_total = 1
        for d in sampled_dims:
            n_total *= d
        if not (bounds.n_vars_min <= n_total <= bounds.n_vars_max):
            raise ValueError(f"dims={sampled_dims!r} does not fit bucket={bucket!r}")
        # Pick a clause count <= n_total (SATBench's gating in step1.1), or
        # honor a SATBench-mimic template count when one is supplied.
        if target_clauses is None:
            target_clause_count = rng.randint(
                bounds.n_clauses_min,
                max(bounds.n_clauses_min, min(bounds.n_clauses_max, n_total)),
            )
        else:
            target_clause_count = max(1, min(int(target_clauses), bounds.n_clauses_max, n_total))
        target_max_clause_len = min(
            int(max_clause_len) if max_clause_len is not None else bounds.max_clause_len,
            bounds.max_clause_len,
            n_total,
        )
        core_max_clause_len = min(3, target_max_clause_len)
        if core_max_clause_len < 2:
            continue
        strategy = rng.choice(_STRATEGIES)

        # SATBench uses module-level random; seed it from our rng.
        random.seed(rng.randrange(2**31))
        try:
            if sat:
                cnf, n_vars, _ = build_structured_sat_from_unsat(
                    list(sampled_dims), target_clause_count, core_max_clause_len, strategy
                )
            else:
                cnf, n_vars, _ = build_structured_unsat_cnf(
                    list(sampled_dims), target_clause_count, core_max_clause_len, strategy
                )
            with Glucose3(bootstrap_with=cnf) as solver:
                solver_says_sat = bool(solver.solve())
                model = solver.get_model() if solver_says_sat else None
            if solver_says_sat != sat:
                continue
        except Exception as e:  # pragma: no cover - SATBench helpers raise on tight bounds
            last_err = e
            continue

        clauses = [list(c) for c in cnf.clauses]
        clauses = _add_long_clause_fillers(
            rng,
            clauses,
            n_vars=int(n_vars),
            sat=bool(sat),
            model=model,
            max_total_clauses=target_clause_count if target_clauses is not None else bounds.n_clauses_max,
            max_clause_len=target_max_clause_len,
        )
        if target_clauses is not None:
            clauses = _trim_or_fill_clauses(
                rng,
                clauses,
                n_vars=int(n_vars),
                sat=bool(sat),
                model=model,
                target_clauses=target_clause_count,
                max_clause_len=target_max_clause_len,
            )
        with Glucose3(bootstrap_with=clauses) as verifier:
            solver_says_sat = bool(verifier.solve())
        if solver_says_sat != sat:
            continue
        if any(len(c) > target_max_clause_len for c in clauses):
            continue
        return clauses, int(n_vars), bool(sat), tuple(sampled_dims)

    raise RuntimeError(
        f"sample_cnf failed after {max_attempts} attempts (bucket={bucket}, sat={sat}); "
        f"last error: {last_err}"
    )


__all__ = ["Bucket", "Strategy", "CnfBounds", "bucket_bounds", "sample_cnf"]
