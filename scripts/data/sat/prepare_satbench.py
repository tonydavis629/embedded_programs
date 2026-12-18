#!/usr/bin/env python
"""Preserve and normalize SATBench CNF records for DPLL validation."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.config.cli import load_cli_config


DEFAULT_OUT_ROOT = Path("data/satbench")


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    """Read JSON or JSONL records while preserving source fields."""
    if path.suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "examples"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError(f"Could not find records in {path}")


def _read_dimacs(path: Path) -> dict[str, Any]:
    """Read one DIMACS CNF file into a normalized record with unknown label."""
    clauses: list[list[int]] = []
    n_vars = 0
    current: list[int] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p"):
            parts = line.split()
            if len(parts) >= 4 and parts[1].lower() == "cnf":
                n_vars = int(parts[2])
            continue
        for token in line.split():
            lit = int(token)
            if lit == 0:
                clauses.append(current)
                current = []
            else:
                current.append(lit)
                n_vars = max(n_vars, abs(lit))
    if current:
        clauses.append(current)
    return {
        "id": path.stem,
        "n_vars": n_vars,
        "clauses": clauses,
        "satisfiable": None,
    }


def _coerce_bool(value: Any) -> bool | None:
    """Convert common SATBench label encodings into booleans."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"sat", "satisfiable", "true", "1", "yes"}:
            return True
        if normalized in {"unsat", "unsatisfiable", "false", "0", "no"}:
            return False
    raise ValueError(f"Unsupported satisfiability label {value!r}")


def _normalize_record(record: dict[str, Any], source: str, idx: int) -> dict[str, Any]:
    """Keep only generic CNF fields needed by static-register validation."""
    if "clauses" not in record:
        raise ValueError(f"Record {idx} from {source} has no clauses field")
    clauses = [[int(lit) for lit in clause] for clause in record["clauses"]]
    n_vars = int(record.get("n_vars") or record.get("num_vars") or 0)
    for clause in clauses:
        for lit in clause:
            if lit == 0:
                raise ValueError(f"Record {idx} from {source} uses literal 0 inside a clause")
            n_vars = max(n_vars, abs(lit))

    label = record.get("satisfiable", record.get("sat", record.get("label")))
    return {
        "id": record.get("id", f"{Path(source).stem}-{idx}"),
        "source": source,
        "n_vars": n_vars,
        "clauses": clauses,
        "satisfiable": _coerce_bool(label),
        "raw": record,
    }


def _iter_records(source: Path) -> Iterable[dict[str, Any]]:
    """Yield normalized records from JSON/JSONL files or DIMACS CNF files."""
    files = sorted(source.rglob("*")) if source.is_dir() else [source]
    for path in files:
        if path.is_dir():
            continue
        if path.suffix in {".json", ".jsonl"}:
            for idx, record in enumerate(_read_json_records(path)):
                yield _normalize_record(record, str(path), idx)
        elif path.suffix in {".cnf", ".dimacs"}:
            record = _read_dimacs(path)
            yield _normalize_record(record, str(path), 0)


def prepare_satbench(source: Path, out_root: Path) -> Path:
    """Copy raw SATBench data and write normalized JSONL records."""
    raw_root = out_root / "raw"
    normalized_path = out_root / "normalized.jsonl"
    out_root.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        if raw_root.exists():
            shutil.rmtree(raw_root)
        shutil.copytree(source, raw_root)
    else:
        raw_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, raw_root / source.name)

    count = 0
    with normalized_path.open("w", encoding="utf-8") as handle:
        for record in _iter_records(source):
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"No SATBench records found under {source}")
    return normalized_path


def main() -> None:
    """Run SATBench preservation and normalization from the command line."""
    args = load_cli_config(
        description=__doc__,
        defaults={'out_root': DEFAULT_OUT_ROOT},
        path_fields={'out_root', 'source'},
        required_fields={'source'},
    )

    normalized = prepare_satbench(args.source, args.out_root)
    print(normalized)


if __name__ == "__main__":
    main()
