"""SATBench-like CNF sampler over the full raw variable namespace."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from pysat.solvers import Glucose3

from embedded_programs.sat.data.satbench_profile import (
    SATBENCH_STRATEGIES,
    SATBenchSlot,
    structural_metrics,
)


@dataclass(frozen=True)
class SampledSATBenchCNF:
    """Generated raw CNF plus sampler diagnostics."""

    clauses: list[list[int]]
    source_n_vars: int
    satisfiable: bool
    dims: tuple[int, ...]
    active_raw_vars: tuple[int, ...]
    strategy: str
    reason: str
    core_vars: tuple[int, ...]
    core_clauses: tuple[tuple[int, ...], ...]
    filler_clauses: tuple[tuple[int, ...], ...]
    template_id: str


@dataclass(frozen=True)
class StructuralGateResult:
    """Outcome of source-slot structural checks."""

    ok: bool
    failures: tuple[str, ...]
    metrics: dict[str, Any]


def _is_sat(clauses: list[list[int]]) -> bool:
    with Glucose3(bootstrap_with=clauses) as solver:
        return bool(solver.solve())


def _model_for(clauses: list[list[int]]) -> list[int] | None:
    with Glucose3(bootstrap_with=clauses) as solver:
        if not solver.solve():
            return None
        return solver.get_model()


def _assignment(rng: random.Random, model: list[int] | None, n_vars: int) -> dict[int, bool]:
    values = {var: rng.random() < 0.5 for var in range(1, int(n_vars) + 1)}
    for lit in model or []:
        lit = int(lit)
        if lit:
            values[abs(lit)] = lit > 0
    return values


def _clause_key(clause: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(int(lit) for lit in clause if int(lit) != 0))


def _tautological(clause: list[int] | tuple[int, ...]) -> bool:
    lits = {int(lit) for lit in clause}
    return any(-lit in lits for lit in lits)


def _append_unique(clauses: list[list[int]], keys: set[tuple[int, ...]], clause: list[int]) -> bool:
    if not clause or _tautological(clause):
        return False
    key = _clause_key(clause)
    if key in keys:
        return False
    keys.add(key)
    clauses.append([int(lit) for lit in clause])
    return True


def select_core_vars(strategy: str, num_clauses: int) -> int:
    """Mirror SATBench's strategy-specific core variable count."""
    if strategy in {"cycle", "frozen"}:
        return max(2, int(num_clauses) - 1)
    if strategy == "exactly_one_blocked":
        n = 1
        while (1 + n + n * (n - 1) // 2) <= int(num_clauses):
            n += 1
        return max(1, n - 1)
    if strategy == "full_block":
        n = 1
        while (2 ** (n + 1)) <= int(num_clauses):
            n += 1
        return max(1, n)
    if strategy == "xor_chain":
        return max(2, int(num_clauses) // 2)
    raise ValueError(f"unknown strategy: {strategy}")


def valid_strategies(total_vars: int, num_clauses: int) -> list[str]:
    out: list[str] = []
    for strategy in SATBENCH_STRATEGIES:
        try:
            if select_core_vars(strategy, num_clauses) <= int(total_vars):
                out.append(strategy)
        except ValueError:
            continue
    return out or ["full_block"]


def _build_unsat_core(
    rng: random.Random,
    *,
    variable_pool: tuple[int, ...],
    num_clauses: int,
    strategy: str,
) -> tuple[list[list[int]], tuple[int, ...], str]:
    n_vars = select_core_vars(strategy, num_clauses)
    if n_vars > len(variable_pool):
        raise ValueError("core too large for SATBench namespace")
    vars_ = tuple(rng.sample(tuple(int(v) for v in variable_pool), n_vars))
    if strategy == "cycle":
        core = [[-vars_[i], vars_[i + 1]] for i in range(n_vars - 1)]
        core.append([-vars_[-1], -vars_[0]])
        core.append([vars_[0]])
        reason = "cycle"
    elif strategy == "frozen":
        core = [[vars_[0]]]
        core.extend([[-vars_[i], vars_[i + 1]] for i in range(n_vars - 1)])
        core.append([-vars_[-1]])
        reason = "frozen"
    elif strategy == "exactly_one_blocked":
        core = [list(vars_)]
        core.extend([[-vars_[i], -vars_[j]] for i in range(n_vars) for j in range(i + 1, n_vars)])
        core.extend([[-var] for var in vars_])
        reason = "exactly_one_blocked"
    elif strategy == "full_block":
        core = [
            [-var if (bits >> idx) & 1 else var for idx, var in enumerate(vars_)]
            for bits in range(2**n_vars)
        ]
        reason = "full_block"
    elif strategy == "xor_chain":
        core = []
        for left, right in zip(vars_, vars_[1:]):
            core.append([left, -right])
            core.append([-left, right])
        core.append([vars_[0], vars_[-1]])
        core.append([-vars_[0], -vars_[-1]])
        reason = "xor_chain"
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    if len(core) > int(num_clauses):
        raise ValueError("core has too many clauses")
    return core, vars_, reason


def _pick_clause_vars(
    rng: random.Random,
    *,
    variable_pool: tuple[int, ...],
    width: int,
    active: set[int],
    active_target: int,
) -> list[int]:
    pool = tuple(int(v) for v in variable_pool)
    width = max(1, min(int(width), len(pool)))
    vars_: list[int] = []
    missing = max(0, int(active_target) - len(active))
    if missing:
        unseen = [v for v in pool if v not in active]
        rng.shuffle(unseen)
        vars_.extend(unseen[: min(width, missing, len(unseen))])
    while len(vars_) < width:
        var = pool[rng.randrange(len(pool))]
        if var not in vars_:
            vars_.append(var)
    rng.shuffle(vars_)
    return vars_


def _random_filler_clause(
    rng: random.Random,
    *,
    slot: SATBenchSlot,
    variable_pool: tuple[int, ...],
    active: set[int],
    active_target: int,
    assignment: dict[int, bool] | None,
) -> list[int]:
    missing = max(0, int(active_target) - len(active))
    guided_width = min(slot.max_clause_len, max(slot.sample_width(rng), missing))
    width = max(1, min(guided_width, len(variable_pool)))
    vars_ = _pick_clause_vars(
        rng,
        variable_pool=variable_pool,
        width=width,
        active=active,
        active_target=active_target,
    )
    clause = [var if rng.random() < 0.5 else -var for var in vars_]
    if assignment is not None and not any((lit > 0) == assignment.get(abs(lit), False) for lit in clause):
        pos = rng.randrange(len(clause))
        var = abs(clause[pos])
        clause[pos] = var if assignment.get(var, False) else -var
    return clause


def _dedupe_and_shuffle(
    rng: random.Random,
    *,
    core: list[list[int]],
    fillers: list[list[int]],
) -> tuple[list[list[int]], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    core_keys: set[tuple[int, ...]] = set()
    core_out: list[list[int]] = []
    for clause in core:
        _append_unique(core_out, core_keys, list(clause))
    filler_out: list[list[int]] = []
    keys = set(core_keys)
    for clause in fillers:
        _append_unique(filler_out, keys, list(clause))
    clauses = [list(c) for c in core_out + filler_out]
    rng.shuffle(clauses)
    return (
        clauses,
        tuple(tuple(c) for c in core_out),
        tuple(tuple(c) for c in filler_out),
    )


def _fillers(
    rng: random.Random,
    *,
    slot: SATBenchSlot,
    variable_pool: tuple[int, ...],
    core: list[list[int]],
    target_clauses: int,
    assignment: dict[int, bool] | None = None,
) -> list[list[int]]:
    active = {abs(lit) for clause in core for lit in clause}
    fillers: list[list[int]] = []
    keys = {_clause_key(clause) for clause in core}
    target_active = max(len(active), min(len(variable_pool), max(1, slot.active_vars)))
    attempts = 0
    while len(core) + len(fillers) < int(target_clauses):
        attempts += 1
        clause = _random_filler_clause(
            rng,
            slot=slot,
            variable_pool=variable_pool,
            active=active,
            active_target=target_active,
            assignment=assignment,
        )
        if _append_unique(fillers, keys, clause):
            active.update(abs(lit) for lit in clause)
            continue
        if attempts > max(512, int(target_clauses) * 512):
            raise RuntimeError("could not sample enough unique filler clauses")
    return fillers


def _sample_unsat(
    rng: random.Random,
    slot: SATBenchSlot,
    *,
    variable_pool: tuple[int, ...],
    target_clauses: int,
    strategy: str,
) -> SampledSATBenchCNF:
    core, core_vars, reason = _build_unsat_core(
        rng,
        variable_pool=variable_pool,
        num_clauses=target_clauses,
        strategy=strategy,
    )
    fillers = _fillers(
        rng,
        slot=slot,
        variable_pool=variable_pool,
        core=core,
        target_clauses=target_clauses,
    )
    clauses, core_tuple, filler_tuple = _dedupe_and_shuffle(rng, core=core, fillers=fillers)
    if len(clauses) != int(target_clauses):
        raise RuntimeError("dedupe changed generated clause count")
    if _is_sat(clauses):
        raise RuntimeError("UNSAT sampler produced SAT formula")
    return SampledSATBenchCNF(
        clauses=clauses,
        source_n_vars=slot.source_n_vars,
        satisfiable=False,
        dims=slot.dims,
        active_raw_vars=tuple(variable_pool),
        strategy=strategy,
        reason=reason,
        core_vars=tuple(int(v) for v in core_vars),
        core_clauses=core_tuple,
        filler_clauses=filler_tuple,
        template_id=slot.template_id,
    )


def _sample_sat(
    rng: random.Random,
    slot: SATBenchSlot,
    *,
    variable_pool: tuple[int, ...],
    strategy: str,
) -> SampledSATBenchCNF:
    target_clauses = int(slot.num_clauses)
    core, core_vars, reason = _build_unsat_core(
        rng,
        variable_pool=variable_pool,
        num_clauses=target_clauses + 1,
        strategy=strategy,
    )
    core_indices = list(range(len(core)))
    rng.shuffle(core_indices)
    for removed in core_indices:
        candidate_core = [clause for idx, clause in enumerate(core) if idx != removed]
        model = _model_for(candidate_core)
        if model is None:
            continue
        assignment = _assignment(rng, model, slot.source_n_vars)
        fillers = _fillers(
            rng,
            slot=slot,
            variable_pool=variable_pool,
            core=candidate_core,
            target_clauses=target_clauses,
            assignment=assignment,
        )
        clauses, core_tuple, filler_tuple = _dedupe_and_shuffle(
            rng,
            core=candidate_core,
            fillers=fillers,
        )
        if len(clauses) != target_clauses:
            continue
        if _is_sat(clauses):
            return SampledSATBenchCNF(
                clauses=clauses,
                source_n_vars=slot.source_n_vars,
                satisfiable=True,
                dims=slot.dims,
                active_raw_vars=tuple(variable_pool),
                strategy=strategy,
                reason=f"removed_core_clause_from_{reason}",
                core_vars=tuple(int(v) for v in core_vars),
                core_clauses=core_tuple,
                filler_clauses=filler_tuple,
                template_id=slot.template_id,
            )
    raise RuntimeError("could not remove a core clause to create a SAT formula")


def structural_gate(clauses: list[list[int]], slot: SATBenchSlot) -> StructuralGateResult:
    """Check generated CNF structure against the selected source slot."""
    metrics = structural_metrics(clauses, source_n_vars=slot.source_n_vars)
    failures: list[str] = []
    keys = [_clause_key(clause) for clause in clauses]
    if len(keys) != len(set(keys)):
        failures.append("duplicate_clause")
    if any(_tautological(clause) for clause in clauses):
        failures.append("tautological_clause")
    if metrics["num_clauses"] != slot.num_clauses:
        failures.append("clause_count")
    if metrics["max_clause_len"] > max(slot.max_clause_len, select_core_vars(slot.strategy, slot.num_clauses)):
        failures.append("max_clause_len")

    active_delta = abs(float(metrics["active_fill"]) - float(slot.active_fill))
    if active_delta > max(0.20, 0.35 * max(slot.active_fill, 0.05)):
        failures.append("active_fill")
    cpav_delta = abs(float(metrics["clauses_per_active_var"]) - float(slot.clauses_per_active_var))
    if cpav_delta > max(1.0, 0.75 * max(slot.clauses_per_active_var, 0.1)):
        failures.append("clauses_per_active_var")

    for name, present in metrics["structural_flags"].items():
        if bool(present) and not bool(slot.source_flags.get(name, False)):
            failures.append(name)
    return StructuralGateResult(ok=not failures, failures=tuple(failures), metrics=metrics)


def sample_satbench_like_cnf(
    rng: random.Random,
    slot: SATBenchSlot,
    *,
    sat: bool | None = None,
    max_attempts: int = 64,
    require_gate: bool = True,
    support_mode: str = "source_active_vars",
) -> SampledSATBenchCNF:
    """Sample a raw CNF against one SATBench source slot.

    In the canonical production mode, conflict cores and filler clauses use
    only the source row's active raw variable IDs. ``source_n_vars`` still
    remains ``product(dims)`` so copied source prose keeps SATBench's raw
    namespace gaps without requiring unnamed entities to appear in conditions.
    """
    target_sat = slot.satisfiable if sat is None else bool(sat)
    if support_mode != "source_active_vars":
        raise ValueError(f"unknown support_mode: {support_mode}")
    variable_pool = tuple(slot.active_raw_vars) or tuple(range(1, slot.source_n_vars + 1))
    last_err: Exception | None = None
    for _ in range(max_attempts):
        strategy = slot.strategy
        valid = valid_strategies(len(variable_pool), slot.num_clauses + int(target_sat))
        if strategy not in valid:
            strategy = rng.choice(valid)
        try:
            sample = (
                _sample_sat(rng, slot, variable_pool=variable_pool, strategy=strategy)
                if target_sat
                else _sample_unsat(
                    rng,
                    slot,
                    variable_pool=variable_pool,
                    target_clauses=slot.num_clauses,
                    strategy=strategy,
                )
            )
            if _is_sat(sample.clauses) != target_sat:
                raise RuntimeError("solver label mismatch")
            gate = structural_gate(sample.clauses, slot)
            if require_gate and not gate.ok:
                raise RuntimeError(f"structural_gate:{','.join(gate.failures)}")
            return sample
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(
        f"sample_satbench_like_cnf failed for template={slot.template_id} "
        f"sat={target_sat} after {max_attempts} attempts; last={last_err}"
    )


def sample_from_slots(
    rng: random.Random,
    slots: list[SATBenchSlot],
    *,
    sat_balance: float | None = None,
    max_attempts: int = 64,
) -> SampledSATBenchCNF:
    """Pick a source slot uniformly and sample a SATBench-like CNF."""
    if not slots:
        raise ValueError("cannot sample without SATBench slots")
    slot = slots[rng.randrange(len(slots))]
    sat = None if sat_balance is None else rng.random() < float(sat_balance)
    return sample_satbench_like_cnf(rng, slot, sat=sat, max_attempts=max_attempts)


__all__ = [
    "SampledSATBenchCNF",
    "StructuralGateResult",
    "sample_from_slots",
    "sample_satbench_like_cnf",
    "select_core_vars",
    "structural_gate",
    "valid_strategies",
]
