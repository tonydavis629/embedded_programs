"""Canonical SAT dataset builder.

This is the SAT analogue of the arithmetic v11.1 generation path: workers
stream directly into the final train/eval JSONL files, flushing durable output
periodically so training can consume records while the build is still running.

Run:

  python scripts/data/sat/generate_training.py path/to/config.yaml
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pysat.solvers import Glucose3

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.config.cli import ConfigNamespace, load_yaml_mapping, parse_config_path
from embedded_programs.sat.data.canonical import active_var_count, canonicalize_record
from embedded_programs.sat.data.dataset import SATBenchSyntheticGenerator, load_satbench_eval
from embedded_programs.sat.data.gpt_phrasing import (
    PhrasedRecord,
    check_record_consistency_sync,
    phrase_source_anchored_record_sync,
)
from embedded_programs.sat.data.satbench_profile import (
    SATBenchSlot,
    build_satbench_slots,
    connector_flags,
    scenario_head,
    source_clauses as _source_clauses,
    source_dims as _dims,
    source_n_vars,
    structural_rate_profile,
    text_for_record as _text,
)
from embedded_programs.sat.data.satbench_sampler import (
    sample_satbench_like_cnf,
)


THEME_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wizard", ("wizard", "spell", "magic", "magical", "dragon", "knight", "quest", "realm")),
    ("alien", ("alien", "species", "zoo", "creature", "trait", "habitat", "animal")),
    ("astronaut", ("astronaut", "space", "planet", "module", "mission", "orbital", "lunar")),
    ("drone", ("drone", "delivery", "zone")),
    ("robot", ("robot", "android", "autonomous", "ai feature")),
    ("student", ("student", "school", "course", "class", "curriculum")),
    ("chef", ("chef", "dish", "cuisine", "kitchen", "cooking", "meal")),
    ("research", ("research", "researcher", "scientist", "experiment", "laboratory", " lab ")),
    ("library", ("library", "librarian", "book", "archive")),
    ("maintenance", ("maintenance", "mechanic", "system", "equipment")),
    ("work", ("agent", "task", "operations", "service", "assignment")),
)

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset_name": "sat_production_v1",
    "source_jsonl": Path("data/satbench/normalized.jsonl"),
    "output_dir": Path("data/sat_production_v1"),
    "train_size": 100000,
    "train_pool_name": "train_full.jsonl",
    "train_output_name": "train.jsonl",
    "eval_iid_output_name": "eval_iid.jsonl",
    "eval_strategy_output_name": "eval_strategy.jsonl",
    "eval_short_output_name": "eval_short.jsonl",
    "eval_long_output_name": "eval_long.jsonl",
    "eval_iid_size": 1000,
    "eval_strategy_size": 1000,
    "eval_short_size": 1000,
    "eval_long_size": 1000,
    "seed": 20260501,
    "workers": 32,
    "per_worker_concurrency": 256,
    "flush_every": 100,
    "phrasing_mode": "gpt",
    "prose_mode": "source_anchored",
    "variable_support": "source_active_vars",
    "writer_model": "openai/gpt-4o",
    "verifier_model": None,
    "llm_consistency_check": True,
    "row_timeout_s": 180.0,
    "max_attempts_per_row": 25,
    "bucket": "full",
    "sat_balance": None,
    "canonicalize": True,
    "generate": True,
    "partition": True,
    "resume": False,
}

PATH_FIELDS = {"source_jsonl", "output_dir"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _repair_jsonl_tail(path: Path) -> None:
    """Trim an interrupted append without hiding corruption in earlier rows."""
    if not path.exists():
        path.touch(exist_ok=True)
        return
    text = path.read_text(encoding="utf-8")
    if not text:
        return

    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    changed = not text.endswith("\n")
    while lines:
        try:
            json.loads(lines[-1])
            break
        except json.JSONDecodeError:
            lines.pop()
            changed = True

    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path} has corrupt JSONL before the append tail at line {idx}") from exc

    if changed:
        normalized = "\n".join(lines)
        path.write_text((normalized + "\n") if normalized else "", encoding="utf-8")


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _theme_hint_from_text(text: str) -> str | None:
    haystack = f" {text.lower()} "
    for theme, keywords in THEME_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            return theme
    return None


def _is_sat(clauses: list[list[int]]) -> bool:
    with Glucose3(bootstrap_with=clauses) as solver:
        return bool(solver.solve())


def _sample_like_template(
    rng: random.Random,
    template: dict[str, Any] | SATBenchSlot,
    *,
    sat_balance: float | None,
) -> tuple[list[list[int]], int, bool, tuple[int, ...], str, str]:
    slot = template if isinstance(template, SATBenchSlot) else build_satbench_slots([template])[0]
    sat = None if sat_balance is None else rng.random() < float(sat_balance)
    sample = sample_satbench_like_cnf(rng, slot, sat=sat, support_mode="source_active_vars")
    return (
        [list(clause) for clause in sample.clauses],
        int(sample.source_n_vars),
        bool(sample.satisfiable),
        tuple(sample.dims),
        str(sample.strategy),
        str(sample.reason),
    )


def _hard_text_ok(row: dict[str, Any]) -> bool:
    raw = row.get("raw") or {}
    conditions = [str(c) for c in raw.get("conditions") or []]
    if any(re.search(r"\bif\b.+\bthen\b", condition, re.I) for condition in conditions):
        return False
    if any("or both" in condition.lower() for condition in conditions):
        return False
    if any("or alternatively" in condition.lower() for condition in conditions):
        return False
    if any(
        "at least one of the following must hold" in condition.lower()
        or "at least one of:" in condition.lower()
        for condition in conditions
    ):
        return False
    fields = [str(raw.get("scenario", "")), str(raw.get("variable_mapping", "")), str(raw.get("question", "")), *conditions]
    if any(re.search(r"</?\s*(scenario|variable|conditions|final question|question|readable)[^>]*>", field, re.I) for field in fields):
        return False
    return True


def _row_from_phrased(
    *,
    row_id: str,
    clauses: list[list[int]],
    n_vars: int,
    sat: bool,
    dims: tuple[int, ...],
    phrased: PhrasedRecord,
    writer_model: str,
    verifier_model: str | None,
    verifier_status: str,
) -> dict[str, Any]:
    """Convert SATBench prompt output into the normalized row schema."""
    if len(phrased.conditions) != len(clauses):
        raise ValueError(f"condition count mismatch: expected {len(clauses)}, got {len(phrased.conditions)}")
    return {
        "id": row_id,
        "n_vars": int(n_vars),
        "clauses": [list(clause) for clause in clauses],
        "satisfiable": bool(sat),
        "raw": {
            "scenario": phrased.scenario,
            "variable_mapping": phrased.variable_mapping,
            "conditions": [
                f"{idx + 1}. {condition.strip()}"
                for idx, condition in enumerate(phrased.conditions)
            ],
            "question": phrased.question,
            "dims": list(dims),
            "source_dims": list(dims),
            "source_n_vars": int(n_vars),
            "source_clauses": [list(clause) for clause in clauses],
            "readable": phrased.readable,
            "generation_protocol": "satbench_source_anchored_conditions_v1",
            "writer_model": writer_model,
            "verifier_model": verifier_model,
            "verifier_status": verifier_status,
        },
    }


def _source_surface_diagnostics(slot: SATBenchSlot, phrased: PhrasedRecord) -> dict[str, Any]:
    """Record source-copy diagnostics without changing generated supervision."""
    return {
        "template_id": slot.template_id,
        "scenario_copied": phrased.scenario == slot.scenario,
        "variable_mapping_copied": phrased.variable_mapping == slot.variable_mapping,
        "question_copied": phrased.question == slot.question,
        "source_condition_count": len(slot.source_conditions),
        "generated_condition_count": len(phrased.conditions),
        "source_active_raw_vars": list(slot.active_raw_vars),
        "scenario_head": slot.scenario_head,
        "question_string": slot.question_string,
        "source_connector_flags": dict(slot.connector_flags),
        "generated_connector_flags": connector_flags(tuple(phrased.conditions)),
    }


def _annotate_source_anchored_row(
    row: dict[str, Any],
    *,
    slot: SATBenchSlot,
    phrased: PhrasedRecord,
    strategy: str,
    reason: str,
) -> dict[str, Any]:
    """Attach SATBench source-anchored protocol metadata to a generated row."""
    raw = dict(row.get("raw") or {})
    raw["source_kind"] = "sat_production_generated"
    raw["template_id"] = slot.template_id
    raw["satbench_strategy"] = strategy
    raw["sat_reason" if bool(row.get("satisfiable", False)) else "unsat_reason"] = reason
    raw["source_surface"] = _source_surface_diagnostics(slot, phrased)
    row = dict(row)
    row["raw"] = raw
    return row


def _attach_source_diagnostics(
    row: dict[str, Any],
    *,
    clauses: list[list[int]],
    n_vars: int,
    dims: tuple[int, ...],
) -> dict[str, Any]:
    """Store raw SATBench namespace fields before optional canonicalization."""
    raw = dict(row.get("raw") or {})
    raw["source_clauses"] = [list(clause) for clause in clauses]
    raw["source_n_vars"] = int(n_vars)
    raw["source_dims"] = list(dims)
    raw.setdefault("dims", list(dims))
    row = dict(row)
    row["raw"] = raw
    row["n_vars"] = int(n_vars)
    row["clauses"] = [list(clause) for clause in clauses]
    return row


def _profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    questions = Counter(str((row.get("raw") or {}).get("question", "")).strip() for row in rows)
    top_question_count = questions.most_common(1)[0][1] if questions else 0
    def _row_scenario_head(row: dict[str, Any]) -> str:
        raw = row.get("raw") or {}
        source_surface = raw.get("source_surface") if isinstance(raw.get("source_surface"), dict) else {}
        return str(source_surface.get("scenario_head") or scenario_head(str(raw.get("scenario", ""))))

    scenario_heads = Counter(
        _row_scenario_head(row) for row in rows
    )
    top_scenario_head_count = scenario_heads.most_common(1)[0][1] if scenario_heads else 0
    conditions = [
        str(condition)
        for row in rows
        for condition in ((row.get("raw") or {}).get("conditions") or [])
    ]
    condition_text = " ".join(conditions).lower()
    pronouns = re.findall(r"\b(he|she|they|him|her|them|his|hers|their|theirs|it|its)\b", condition_text)
    condition_tokens = re.findall(r"\b\w+\b", condition_text)
    connector_rate_flags = {
        "if_then": sum(bool(re.search(r"\bif\b.+\bthen\b", c, re.I)) for c in conditions) / max(len(conditions), 1),
        "or_both": sum("or both" in c.lower() for c in conditions) / max(len(conditions), 1),
        "or_alternatively": sum("or alternatively" in c.lower() for c in conditions) / max(len(conditions), 1),
        "at_least_one_following": sum(
            "at least one of the following must hold" in c.lower() for c in conditions
        )
        / max(len(conditions), 1),
    }
    return {
        "n": len(rows),
        "sat_balance": dict(Counter(bool(row.get("satisfiable")) for row in rows)),
        "dims": dict(Counter("x".join(map(str, _dims(row))) for row in rows)),
        "clause_counts": dict(Counter(len(_source_clauses(row)) for row in rows)),
        "strategy": dict(Counter(str((row.get("raw") or {}).get("satbench_strategy", "unknown")) for row in rows)),
        "active_vars_mean": sum(active_var_count(_source_clauses(row)) for row in rows) / max(len(rows), 1),
        "token_length_mean": sum(len(_text(row).split()) for row in rows) / max(len(rows), 1),
        "question_unique": len(questions),
        "question_unique_rate": len(questions) / max(len(rows), 1),
        "top_question_rate": top_question_count / max(len(rows), 1),
        "top_questions": questions.most_common(20),
        "theme_counts": dict(Counter(_theme_hint_from_text(_text(row)) or "other" for row in rows)),
        "scenario_head_unique": len(scenario_heads),
        "scenario_head_unique_rate": len(scenario_heads) / max(len(rows), 1),
        "top_scenario_head_rate": top_scenario_head_count / max(len(rows), 1),
        "scenario_head_counts": dict(scenario_heads.most_common(20)),
        "condition_pronoun_rate": len(pronouns) / max(len(condition_tokens), 1),
        "if_then_count": sum(bool(re.search(r"\bif\b.+\bthen\b", c, re.I)) for c in conditions),
        "or_both_count": sum("or both" in c.lower() for c in conditions),
        "connector_rate_flags": connector_rate_flags,
        "structural_rates": structural_rate_profile(rows),
    }


WORKER_ID_RE = re.compile(r"^sat-prod-\d+-(\d{3})-\d{8}$")


def _quota_for_worker(total: int, workers: int, worker_id: int) -> int:
    per = int(total) // max(int(workers), 1)
    rem = int(total) - per * max(int(workers), 1)
    return per + (1 if worker_id < rem else 0)


def _output_paths(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = Path(args.output_dir)
    return {
        "pool": output_dir / str(args.train_pool_name),
        "train": output_dir / str(args.train_output_name),
        "eval_iid": output_dir / str(args.eval_iid_output_name),
        "eval_strategy": output_dir / str(args.eval_strategy_output_name),
        "eval_short": output_dir / str(args.eval_short_output_name),
        "eval_long": output_dir / str(args.eval_long_output_name),
    }


def _prepare_streaming_outputs(paths: dict[str, Path], *, resume: bool) -> None:
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            _repair_jsonl_tail(path)
        else:
            path.write_text("", encoding="utf-8")


def _worker_id_for(row: dict[str, Any]) -> int | None:
    match = WORKER_ID_RE.match(str(row.get("id", "")))
    return int(match.group(1)) if match else None


def _worker_counts(path: Path, workers: int) -> dict[int, int]:
    counts = {worker_id: 0 for worker_id in range(workers)}
    if not path.exists():
        return counts
    for row in _read_jsonl(path):
        worker_id = _worker_id_for(row)
        if worker_id is not None and worker_id in counts:
            counts[worker_id] += 1
    return counts


def _append_lines_locked(path: Path, lines: list[str]) -> None:
    if not lines:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_short_eval_candidate(row: dict[str, Any]) -> bool:
    return source_n_vars(row) <= 12 and len(_source_clauses(row)) <= 8


def _is_long_eval_candidate(row: dict[str, Any]) -> bool:
    return source_n_vars(row) >= 36 or len(_source_clauses(row)) >= 25


def _eligible_for_split(row: dict[str, Any], split: str) -> bool:
    if split in {"eval_iid", "eval_strategy"}:
        return True
    if split == "eval_short":
        return _is_short_eval_candidate(row)
    if split == "eval_long":
        return _is_long_eval_candidate(row)
    return False


def _choose_online_split(
    row: dict[str, Any],
    *,
    local_seen: int,
    worker_target: int,
    split_counts: dict[str, int],
    split_targets: dict[str, int],
) -> str:
    eval_target = sum(split_targets.values())
    if eval_target <= 0:
        return "train"
    desired_eval = math.floor(local_seen * eval_target / max(worker_target, 1))
    if sum(split_counts.values()) >= desired_eval:
        return "train"

    candidates = [
        split
        for split in ("eval_short", "eval_long", "eval_strategy", "eval_iid")
        if split_counts.get(split, 0) < split_targets.get(split, 0) and _eligible_for_split(row, split)
    ]
    if not candidates:
        return "train"

    due = []
    for split in candidates:
        desired = math.floor(local_seen * split_targets[split] / max(worker_target, 1))
        deficit = desired - split_counts.get(split, 0)
        if deficit > 0:
            due.append((deficit, split_targets[split] - split_counts.get(split, 0), split))
    if due:
        return max(due)[2]
    return max((split_targets[split] - split_counts.get(split, 0), split) for split in candidates)[1]


def _flush_pending(pending: dict[str, list[str]]) -> None:
    for path_str, lines in pending.items():
        _append_lines_locked(Path(path_str), lines)
        lines.clear()


def _worker(job: tuple[Any, ...]) -> tuple[int, dict[str, Any]]:
    (
        worker_id,
        target_count,
        existing,
        seed,
        source_jsonl,
        paths,
        split_targets,
        split_existing,
        bucket,
        sat_balance,
        flush_every,
        canonicalize,
        phrasing_mode,
        writer_model,
        verifier_model,
        llm_consistency_check,
    ) = job
    if existing >= target_count:
        return worker_id, {"target": target_count, "existing": existing, "written": 0, "drops": {}, "sampled": 0}

    rng = random.Random(seed)
    source_records = load_satbench_eval(Path(source_jsonl)) if source_jsonl else []
    templates: list[dict[str, Any] | SATBenchSlot] = build_satbench_slots(source_records) if source_records else []
    gen = SATBenchSyntheticGenerator(seed=seed, bucket=bucket, phrasing_mode="offline")
    for _ in range(existing):
        rng.random()

    drop_counts: Counter[str] = Counter()
    sampled = 0
    written = 0
    since_flush = 0
    next_idx = existing
    split_counts = {str(k): int(v) for k, v in dict(split_existing).items()}
    pending = {str(path): [] for path in paths.values()}
    writer_client = verifier_client = None
    if phrasing_mode == "gpt":
        from openai import OpenAI

        writer_client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
        verifier_client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    while existing + written < target_count:
        sampled += 1
        try:
            if templates:
                template = templates[rng.randrange(len(templates))]
                clauses, n_vars, sat, dims, strategy, reason = _sample_like_template(
                    rng,
                    template,
                    sat_balance=sat_balance,
                )
                row_id = f"sat-prod-{seed}-{worker_id:03d}-{next_idx:08d}"
                if phrasing_mode == "gpt":
                    if not isinstance(template, SATBenchSlot):
                        raise ValueError("gpt source-anchored phrasing requires SATBenchSlot templates")
                    phrased = phrase_source_anchored_record_sync(
                        clauses,
                        n_vars,
                        dims=dims,
                        source_scenario=template.scenario,
                        source_variable_mapping=template.variable_mapping,
                        source_question=template.question,
                        source_conditions=list(template.source_conditions),
                        client=writer_client,
                        model=writer_model,
                        token_budget=template.token_count if isinstance(template, SATBenchSlot) else None,
                    )
                    verifier_status = "not_run"
                    if llm_consistency_check or verifier_model:
                        ok, verifier_status = check_record_consistency_sync(
                            phrased,
                            client=verifier_client,
                            model=verifier_model or writer_model,
                        )
                        if not ok:
                            raise ValueError(f"llm_consistency:{verifier_status}")
                    row = _row_from_phrased(
                        row_id=row_id,
                        clauses=clauses,
                        n_vars=n_vars,
                        sat=sat,
                        dims=dims,
                        phrased=phrased,
                        writer_model=writer_model,
                        verifier_model=verifier_model,
                        verifier_status=verifier_status,
                    )
                    row = _annotate_source_anchored_row(
                        row,
                        slot=template,
                        phrased=phrased,
                        strategy=strategy,
                        reason=reason,
                    )
                elif phrasing_mode == "offline":
                    rec = gen._phrase_offline(clauses, n_vars, sat, dims)
                    row = rec.to_normalized_dict()
                    row["id"] = row_id
                    row = _attach_source_diagnostics(row, clauses=clauses, n_vars=n_vars, dims=dims)
                else:
                    raise ValueError(f"unknown phrasing_mode: {phrasing_mode}")
                if phrasing_mode != "gpt":
                    row["raw"]["source_kind"] = "sat_production_generated"
                    row["raw"]["template_id"] = (
                        template.template_id if isinstance(template, SATBenchSlot) else str(template.get("id", ""))
                    )
                    row["raw"]["satbench_strategy"] = strategy
                    row["raw"]["sat_reason" if sat else "unsat_reason"] = reason
            else:
                rec = gen.sample_record(sat=None if sat_balance is None else rng.random() < sat_balance)
                row = rec.to_normalized_dict()
                row["id"] = f"sat-prod-{seed}-{worker_id:03d}-{next_idx:08d}"
                row = _attach_source_diagnostics(
                    row,
                    clauses=row["clauses"],
                    n_vars=int(row["n_vars"]),
                    dims=tuple(int(d) for d in (row.get("raw") or {}).get("dims", [row["n_vars"]])),
                )
                row["raw"]["source_kind"] = "sat_production_generated"
                row["raw"]["satbench_strategy"] = "offline_structured"
            if not _hard_text_ok(row):
                drop_counts["hard_text_filter"] += 1
                continue
            if _is_sat(row["clauses"]) != bool(row["satisfiable"]):
                drop_counts["solver_label_mismatch"] += 1
                continue
            if canonicalize:
                row = canonicalize_record(row, source_tag="sat_production_generated")

            split = _choose_online_split(
                row,
                local_seen=existing + written + 1,
                worker_target=target_count,
                split_counts=split_counts,
                split_targets=split_targets,
            )
            if split.startswith("eval_"):
                row["raw"]["eval_split"] = split.removeprefix("eval_")
                split_counts[split] += 1
            line = json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n"
            pending[str(paths["pool"])].append(line)
            pending[str(paths[split])].append(line)
            written += 1
            next_idx += 1
            since_flush += 1
            if since_flush >= flush_every:
                _flush_pending(pending)
                since_flush = 0
        except Exception as exc:
            drop_counts[f"{type(exc).__name__}:{str(exc)[:60]}"] += 1
            if sampled > max(10_000, target_count * 20):
                raise RuntimeError(f"worker {worker_id} excessive drops: {drop_counts.most_common(10)}")
    _flush_pending(pending)
    return worker_id, {
        "target": target_count,
        "existing": existing,
        "written": written,
        "sampled": sampled,
        "drops": dict(drop_counts),
        "split_written": {split: split_counts.get(split, 0) - int(split_existing.get(split, 0)) for split in split_targets},
        "split_existing": dict(split_existing),
    }


def generate_pool(args: argparse.Namespace) -> dict[str, Any]:
    if str(getattr(args, "phrasing_mode", "offline")) == "gpt":
        from embedded_programs.sat.data.llm_stream import generate_pool_gpt_streaming

        return generate_pool_gpt_streaming(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _output_paths(args)
    _prepare_streaming_outputs(paths, resume=bool(getattr(args, "resume", False)))
    workers = int(args.workers)
    existing_by_worker = _worker_counts(paths["pool"], workers)
    split_existing_by_worker = {
        split: _worker_counts(paths[split], workers)
        for split in ("eval_iid", "eval_strategy", "eval_short", "eval_long")
    }
    per = int(args.train_size) // workers
    rem = int(args.train_size) - per * workers
    jobs = []
    for worker_id in range(workers):
        target = per + (1 if worker_id < rem else 0)
        split_targets = {
            "eval_iid": _quota_for_worker(int(args.eval_iid_size), workers, worker_id) if bool(args.partition) else 0,
            "eval_strategy": _quota_for_worker(int(args.eval_strategy_size), workers, worker_id) if bool(args.partition) else 0,
            "eval_short": _quota_for_worker(int(args.eval_short_size), workers, worker_id) if bool(args.partition) else 0,
            "eval_long": _quota_for_worker(int(args.eval_long_size), workers, worker_id) if bool(args.partition) else 0,
        }
        split_existing = {
            split: split_existing_by_worker[split].get(worker_id, 0)
            for split in ("eval_iid", "eval_strategy", "eval_short", "eval_long")
        }
        jobs.append(
            (
                worker_id,
                target,
                existing_by_worker.get(worker_id, 0),
                int(args.seed) + worker_id * 9973,
                str(args.source_jsonl or ""),
                {key: str(value) for key, value in paths.items()},
                split_targets,
                split_existing,
                str(args.bucket),
                None if args.sat_balance is None else float(args.sat_balance),
                int(args.flush_every),
                bool(args.canonicalize),
                str(args.phrasing_mode),
                str(args.writer_model),
                None if args.verifier_model in (None, "") else str(args.verifier_model),
                bool(args.llm_consistency_check),
            )
        )

    started = time.time()
    summaries: dict[str, Any] = {}
    drop_counts: Counter[str] = Counter()
    results = [_worker(jobs[0])] if workers == 1 else None
    if results is None:
        with mp.get_context("spawn").Pool(processes=workers) as pool:
            results = list(pool.imap_unordered(_worker, jobs))
    for worker_id, summary in results:
        summaries[f"worker_{worker_id:03d}"] = summary
        for reason, count in (summary.get("drops") or {}).items():
            drop_counts[reason] += int(count)
        print(
            f"[worker {worker_id:03d}] existing={summary['existing']} "
            f"wrote={summary['written']} sampled={summary['sampled']}",
            flush=True,
        )
    total = _line_count(paths["pool"])
    new_written = sum(int(summary.get("written", 0)) for summary in summaries.values())
    existing_total = sum(existing_by_worker.values())
    elapsed = time.time() - started
    return {
        "output_path": str(paths["pool"]),
        "streaming_outputs": {key: str(value) for key, value in paths.items()},
        "flush_every": int(args.flush_every),
        "target": int(args.train_size),
        "existing": existing_total,
        "new_written": new_written,
        "written": total,
        "elapsed_s": elapsed,
        "rows_per_s": new_written / max(elapsed, 1e-9),
        "worker_summaries": summaries,
        "drop_counts": dict(drop_counts),
    }


def summarize_outputs(args: argparse.Namespace) -> dict[str, Any]:
    paths = _output_paths(args)
    pool_path = paths["pool"]
    rows = _read_jsonl(pool_path)
    if not rows:
        raise RuntimeError(f"cannot partition empty pool: {pool_path}")
    train_path = paths["train"]
    iid_path = paths["eval_iid"]
    strategy_path = paths["eval_strategy"]
    short_path = paths["eval_short"]
    long_path = paths["eval_long"]
    train = _read_jsonl(train_path)
    iid = _read_jsonl(iid_path)
    strategy = _read_jsonl(strategy_path)
    short = _read_jsonl(short_path)
    long = _read_jsonl(long_path)
    iid_ids = {str(row.get("id")) for row in iid}
    strategy_ids = {str(row.get("id")) for row in strategy}
    short_ids = {str(row.get("id")) for row in short}
    long_ids = {str(row.get("id")) for row in long}
    train_ids = {str(row.get("id")) for row in train}
    disjoint = (
        not (train_ids & iid_ids)
        and not (train_ids & strategy_ids)
        and not (train_ids & short_ids)
        and not (train_ids & long_ids)
        and not (iid_ids & strategy_ids)
        and not (iid_ids & short_ids)
        and not (iid_ids & long_ids)
        and not (strategy_ids & short_ids)
        and not (strategy_ids & long_ids)
        and not (short_ids & long_ids)
    )
    return {
        "pool_path": str(pool_path),
        "train_path": str(train_path),
        "eval_iid_path": str(iid_path),
        "eval_strategy_path": str(strategy_path),
        "eval_short_path": str(short_path),
        "eval_long_path": str(long_path),
        "counts": {
            "pool": len(rows),
            "train": len(train),
            "eval_iid": len(iid),
            "eval_strategy": len(strategy),
            "eval_short": len(short),
            "eval_long": len(long),
        },
        "profiles": {
            "pool": _profile(rows),
            "train": _profile(train),
            "eval_iid": _profile(iid),
            "eval_strategy": _profile(strategy),
            "eval_short": _profile(short),
            "eval_long": _profile(long),
        },
        "disjoint": disjoint,
    }


def write_manifest(args: argparse.Namespace, generation: dict[str, Any] | None, partition: dict[str, Any] | None) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": str(args.dataset_name),
        "seed": int(args.seed),
        "config": args.to_dict() if hasattr(args, "to_dict") else vars(args),
        "generation": generation,
        "partition": partition,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return manifest


def coerce_sat_build_config(
    config: Mapping[str, Any],
    *,
    config_path: Path | str | None = None,
) -> ConfigNamespace:
    """Merge a SAT build YAML mapping with defaults and normalize path fields."""
    payload = dict(DEFAULT_CONFIG)
    payload.update(dict(config))
    for field in PATH_FIELDS:
        value = payload.get(field)
        if value is not None:
            payload[field] = Path(str(value))
    if config_path is not None:
        payload.setdefault("config_path", str(config_path))
    return ConfigNamespace(payload)


def build_sat_dataset(
    config: Mapping[str, Any],
    *,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate, stream-route, and manifest the canonical SAT dataset."""
    args = coerce_sat_build_config(config, config_path=config_path)
    generation = generate_pool(args) if bool(args.generate) else None
    partition = summarize_outputs(args) if bool(args.partition) else None
    return write_manifest(args, generation, partition)


def main(argv: list[str] | None = None) -> int:
    config_path = parse_config_path(argv, description=__doc__.splitlines()[0])
    config = load_yaml_mapping(config_path)
    manifest = build_sat_dataset(config, config_path=config_path)
    print(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
