"""Canonical CNF transforms for sparse SATBench-style records.

SATBench prompts often describe only the variables that occur in the clauses,
while the raw CNF keeps the original dense variable universe. The solver path
only needs satisfiability-preserving variable identities, so this module maps
active raw variables to ``1..V`` in first-appearance order and stores the raw
shape as diagnostics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from embedded_programs.sat.data._satbench.cnf_utils import decode


@dataclass(frozen=True)
class CanonicalCNF:
    """Canonical CNF plus raw-to-canonical variable map."""

    clauses: list[list[int]]
    n_vars: int
    raw_to_canonical: dict[int, int]


def canonicalize_cnf(clauses: list[list[int]]) -> CanonicalCNF:
    """Map active CNF variables to ``1..V`` in first-appearance order."""
    mapping: dict[int, int] = {}
    out: list[list[int]] = []
    for clause in clauses:
        new_clause: list[int] = []
        for lit in clause:
            lit_int = int(lit)
            if lit_int == 0:
                continue
            raw_var = abs(lit_int)
            if raw_var not in mapping:
                mapping[raw_var] = len(mapping) + 1
            canonical_var = mapping[raw_var]
            new_clause.append(canonical_var if lit_int > 0 else -canonical_var)
        out.append(new_clause)
    return CanonicalCNF(clauses=out, n_vars=len(mapping), raw_to_canonical=mapping)


_ANCHOR_RE = re.compile(
    r"\b(?P<role>[A-Za-z][A-Za-z0-9 _-]{0,48}?)\s+"
    r"(?P<idx>\d+)\s+(?:is|refers to|=)\s+"
    r"(?P<value>.*?)(?="
    r"(?:,\s*(?:and\s+)?|\s+and\s+)[A-Za-z][A-Za-z0-9 _-]{0,48}?\s+"
    r"\d+\s+(?:is|refers to|=)|[.;]|$)",
    re.IGNORECASE,
)
_LET_MEAN_RE = re.compile(
    r"Let\s+x\s*\((?P<vars>[^)]*)\)\s+mean\s+(?P<meaning>.*?)(?:\.|$)",
    re.IGNORECASE | re.DOTALL,
)


def _clean_role(text: str) -> str:
    role = re.sub(r"\s+", " ", text.strip(" :;-")).strip()
    role = re.sub(r"^(?:and|or|the|that|a|an)\s+", "", role, flags=re.IGNORECASE)
    return role.strip() or "axis"


def _clean_value(text: str) -> str:
    value = re.sub(r"\s+", " ", text.strip(" :;-")).strip()
    value = re.sub(r"^(?:and|or)\s+", "", value, flags=re.IGNORECASE)
    return value.strip()


def _role_before_symbol(meaning: str, symbol: str) -> str | None:
    match = re.search(rf"([A-Za-z][A-Za-z0-9 _-]{{0,48}}?)\s+{symbol}\b", meaning)
    if not match:
        return None
    phrase = _clean_role(match.group(1))
    words = phrase.split()
    if not words:
        return None
    return words[-1]


def _infer_roles_from_mapping(mapping: str, arity: int) -> list[str]:
    """Infer axis role nouns from the SATBench ``Let x(...) mean ...`` sentence."""
    out: list[str] = []
    match = _LET_MEAN_RE.search(mapping)
    meaning = match.group("meaning") if match else mapping
    for symbol in ("i", "j", "k")[:arity]:
        role = _role_before_symbol(meaning, symbol)
        if role is not None:
            out.append(role)
    return out


def _parse_semantic_axes_from_variable_mapping(
    source_dims: list[int],
    raw: dict[str, Any],
) -> tuple[list[dict[str, Any]] | None, str]:
    """Parse SATBench's mapping prose into axis names when it gives anchors.

    SATBench rows usually omit structured semantic metadata but include prose
    such as ``"cat 0 is Whiskers"``.  The parser extracts those anchors so real
    and generated rows use the same semantic supervision path; remaining values
    are filled with deterministic numeric names.
    """
    mapping = str(raw.get("variable_mapping", "") or "")
    if not mapping.strip():
        return None, "missing_variable_mapping"
    arity = len(source_dims)
    roles = _infer_roles_from_mapping(mapping, arity)
    values_by_role: dict[str, dict[int, str]] = {}
    role_order: list[str] = []
    for match in _ANCHOR_RE.finditer(mapping):
        role = _clean_role(match.group("role"))
        value = _clean_value(match.group("value"))
        if not value:
            continue
        idx = int(match.group("idx"))
        if role.lower().startswith("here "):
            role = _clean_role(role[5:])
        if role.lower() not in [r.lower() for r in role_order]:
            role_order.append(role)
        key = role.lower()
        values_by_role.setdefault(key, {})[idx] = value

    if not values_by_role:
        return None, "fallback_no_named_mapping"

    axes: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    for axis, dim in enumerate(source_dims):
        role = roles[axis] if axis < len(roles) else None
        key = role.lower() if role else ""
        if key not in values_by_role:
            remaining = [r for r in role_order if r.lower() not in used_keys]
            role = remaining[0] if remaining else (role or f"axis_{axis}")
            key = role.lower()
        used_keys.add(key)
        named = values_by_role.get(key, {})
        values = [str(named.get(i, f"{role} {i}")) for i in range(int(dim))]
        axes.append({"role": str(role), "values": values})

    if any(values_by_role.get(str(axis["role"]).lower()) for axis in axes):
        return axes, "parsed_variable_mapping"
    return None, "fallback_no_named_mapping"


def _fallback_semantic_axes(
    source_dims: list[int],
    raw: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Return prompt-local axis tables, synthesizing numeric names if needed."""
    existing = raw.get("semantic_axes")
    if isinstance(existing, list) and existing:
        out: list[dict[str, Any]] = []
        for axis, item in enumerate(existing[: len(source_dims)]):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", f"axis_{axis}")).strip() or f"axis_{axis}"
            values = [str(v) for v in item.get("values", [])]
            dim = int(source_dims[axis])
            if len(values) < dim:
                values.extend(f"{role} {idx}" for idx in range(len(values), dim))
            out.append({"role": role, "values": values[:dim]})
        if len(out) == len(source_dims):
            return out, "provided_structured_metadata"

    parsed, status = _parse_semantic_axes_from_variable_mapping(source_dims, raw)
    if parsed is not None:
        return parsed, status

    roles = raw.get("semantic_axis_roles") or raw.get("axis_roles") or []
    entities = raw.get("axis_entities") or []
    axes: list[dict[str, Any]] = []
    for axis, dim in enumerate(source_dims):
        role = (
            str(roles[axis]).strip()
            if isinstance(roles, list) and axis < len(roles)
            else f"axis_{axis}"
        ) or f"axis_{axis}"
        if isinstance(entities, list) and axis < len(entities) and isinstance(entities[axis], list):
            values = [str(v) for v in entities[axis]][: int(dim)]
        else:
            values = []
        if len(values) < int(dim):
            values.extend(f"{role} {idx}" for idx in range(len(values), int(dim)))
        axes.append({"role": role, "values": values})
    return axes, status if status.startswith("fallback") else "fallback_numeric_axes"


def build_semantic_literal_targets(
    *,
    source_clauses: list[list[int]],
    source_dims: list[int],
    canonical_var_map: dict[int, int],
    semantic_axes: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Build readable prompt-local tuple targets for each source literal."""
    targets: list[list[dict[str, Any]]] = []
    for clause in source_clauses:
        target_clause: list[dict[str, Any]] = []
        for lit in clause:
            lit_int = int(lit)
            source_var = abs(lit_int)
            try:
                axis_ids = [int(i) for i in decode(source_var, source_dims)]
            except Exception:
                axis_ids = [max(0, source_var - 1)]
            axis_ids = axis_ids[: len(semantic_axes)]
            while len(axis_ids) < len(semantic_axes):
                axis_ids.append(0)
            axis_text_values: list[str] = []
            tuple_parts: list[str] = []
            for axis, value_id in enumerate(axis_ids):
                role = str(semantic_axes[axis].get("role", f"axis_{axis}"))
                values = list(semantic_axes[axis].get("values", []))
                text_value = (
                    str(values[value_id])
                    if 0 <= int(value_id) < len(values)
                    else f"{role} {int(value_id)}"
                )
                axis_text_values.append(text_value)
                tuple_parts.append(f"{role}={text_value}")
            target_clause.append(
                {
                    "polarity": "positive" if lit_int > 0 else "negative",
                    "source_var": int(source_var),
                    "canonical_var": int(canonical_var_map.get(source_var, 0)),
                    "axis_value_ids": [int(i) for i in axis_ids],
                    "axis_text_values": axis_text_values,
                    "text_tuple": "(" + ", ".join(tuple_parts) + ")",
                }
            )
        targets.append(target_clause)
    return targets


def canonicalize_record(
    record: dict[str, Any],
    *,
    source_tag: str | None = None,
) -> dict[str, Any]:
    """Return a normalized record whose top-level CNF uses canonical variables.

    Raw ``clauses``/``n_vars``/``dims`` are preserved under ``raw.source_*`` for
    diagnostics. ``raw.dims`` is changed to the canonical one-dimensional shape
    so any axis heads trained on this record see canonical IDs, not hidden raw
    SATBench dimensions.
    """
    clauses = [[int(lit) for lit in clause] for clause in record.get("clauses", [])]
    canonical = canonicalize_cnf(clauses)
    raw_in = dict(record.get("raw") or {})
    source_dims = list(raw_in.get("dims") or [int(record.get("n_vars", canonical.n_vars))])
    raw = dict(raw_in)
    raw.setdefault("source_clauses", clauses)
    raw.setdefault("source_n_vars", int(record.get("n_vars", canonical.n_vars)))
    raw.setdefault("source_dims", source_dims)
    semantic_axes, metadata_status = _fallback_semantic_axes([int(d) for d in source_dims], raw)
    raw["semantic_axes"] = semantic_axes
    raw["semantic_arity"] = len(semantic_axes)
    raw["semantic_metadata_status"] = metadata_status
    raw["dims"] = [max(1, int(canonical.n_vars))]
    raw["canonical_n_vars"] = int(canonical.n_vars)
    raw["canonical_var_map"] = {
        str(raw_var): int(canon_var)
        for raw_var, canon_var in sorted(canonical.raw_to_canonical.items())
    }
    raw["semantic_literal_targets"] = build_semantic_literal_targets(
        source_clauses=clauses,
        source_dims=[int(d) for d in source_dims],
        canonical_var_map=canonical.raw_to_canonical,
        semantic_axes=semantic_axes,
    )
    if source_tag is not None:
        raw["source"] = source_tag
    out = dict(record)
    out["clauses"] = canonical.clauses
    out["n_vars"] = int(max(1, canonical.n_vars))
    out["raw"] = raw
    return out


def active_var_count(clauses: list[list[int]]) -> int:
    """Return the number of distinct nonzero variables in ``clauses``."""
    return len({abs(int(lit)) for clause in clauses for lit in clause if int(lit) != 0})


__all__ = [
    "CanonicalCNF",
    "active_var_count",
    "build_semantic_literal_targets",
    "canonicalize_cnf",
    "canonicalize_record",
]
