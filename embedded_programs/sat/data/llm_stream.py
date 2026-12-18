"""Streaming SATBench LLM phrasing for the canonical SAT builder.

This path is API-bound, so it keeps a fixed number of row-generation tasks
in flight and writes each accepted row as soon as it completes. Slow or
timed-out rows are dropped and replaced; reaching the target cancels any
remaining inflight work instead of waiting for a straggler.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from embedded_programs.sat.data.canonical import canonicalize_record
from embedded_programs.sat.data.dataset import load_satbench_eval
from embedded_programs.sat.data.gpt_phrasing import (
    check_record_consistency_async,
    phrase_source_anchored_record_async,
)
from embedded_programs.sat.data.satbench_profile import SATBenchSlot, build_satbench_slots


STREAM_ID_RE = re.compile(r"^sat-prod-\d+-stream-(\d{8,})$")


def _api_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _is_fatal_provider_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    message = str(exc).lower()
    return (
        status == 402
        or "error code: 402" in message
        or "insufficient credits" in message
        or ("quota" in message and "exceeded" in message)
    )


def _next_stream_index(path: Path, existing: int) -> int:
    if not path.exists():
        return existing
    max_idx = existing - 1
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            match = STREAM_ID_RE.match(str(row.get("id", "")))
            if match:
                max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


async def _build_one_row(
    *,
    attempt_idx: int,
    seed: int,
    templates: list[dict[str, Any] | SATBenchSlot],
    sat_balance: float | None,
    writer_client: AsyncOpenAI,
    verifier_client: AsyncOpenAI,
    writer_model: str,
    verifier_model: str | None,
    llm_consistency_check: bool,
    row_timeout_s: float,
) -> dict[str, Any]:
    from embedded_programs.sat.data import dataset_build as db

    async def _inner() -> dict[str, Any]:
        rng = random.Random(seed + attempt_idx * 1_000_003)
        template = templates[rng.randrange(len(templates))]
        clauses, n_vars, sat, dims, strategy, reason = db._sample_like_template(
            rng,
            template,
            sat_balance=sat_balance,
        )
        if not isinstance(template, SATBenchSlot):
            raise ValueError("gpt source-anchored phrasing requires SATBenchSlot templates")
        phrased = await phrase_source_anchored_record_async(
            clauses,
            n_vars,
            dims=dims,
            source_scenario=template.scenario,
            source_variable_mapping=template.variable_mapping,
            source_question=template.question,
            source_conditions=list(template.source_conditions),
            client=writer_client,
            model=writer_model,
            token_budget=template.token_count,
        )
        verifier_status = "not_run"
        if llm_consistency_check or verifier_model:
            ok, verifier_status = await check_record_consistency_async(
                phrased,
                client=verifier_client,
                model=verifier_model or writer_model,
            )
            if not ok:
                raise ValueError(f"llm_consistency:{verifier_status}")
        row = db._row_from_phrased(
            row_id=f"sat-prod-{seed}-stream-{attempt_idx:08d}",
            clauses=clauses,
            n_vars=n_vars,
            sat=sat,
            dims=dims,
            phrased=phrased,
            writer_model=writer_model,
            verifier_model=verifier_model,
            verifier_status=verifier_status,
        )
        row = db._annotate_source_anchored_row(
            row,
            slot=template,
            phrased=phrased,
            strategy=strategy,
            reason=reason,
        )
        return row

    return await asyncio.wait_for(_inner(), timeout=row_timeout_s)


async def _generate_async(args: Any) -> dict[str, Any]:
    from embedded_programs.sat.data import dataset_build as db

    paths = db._output_paths(args)
    db._prepare_streaming_outputs(paths, resume=bool(getattr(args, "resume", False)))
    source_records = load_satbench_eval(Path(args.source_jsonl)) if args.source_jsonl else []
    templates = build_satbench_slots(source_records) if source_records else []
    if not templates:
        raise ValueError("gpt phrasing mode requires source_jsonl templates")

    target = int(args.train_size)
    existing = _line_count(paths["pool"])
    accepted_new = 0
    next_attempt = _next_stream_index(paths["pool"], existing)
    first_attempt = next_attempt
    split_targets = {
        "eval_iid": int(args.eval_iid_size) if bool(args.partition) else 0,
        "eval_strategy": int(args.eval_strategy_size) if bool(args.partition) else 0,
        "eval_short": int(args.eval_short_size) if bool(args.partition) else 0,
        "eval_long": int(args.eval_long_size) if bool(args.partition) else 0,
    }
    split_counts = {split: _line_count(paths[split]) for split in split_targets}
    workers = max(1, int(getattr(args, "workers", 32)))
    per_worker_concurrency = max(1, int(getattr(args, "per_worker_concurrency", 256)))
    total_concurrency = workers * per_worker_concurrency
    row_timeout_s = float(getattr(args, "row_timeout_s", 180.0))
    max_attempts = max(1, int(getattr(args, "max_attempts_per_row", 25))) * max(target - existing, 1)
    flush_every = int(args.flush_every)
    pending_lines = {str(path): [] for path in paths.values()}
    drop_counts: Counter[str] = Counter()
    started = time.time()
    last_log = started

    client_kwargs = {
        "base_url": os.environ.get("OPENAI_BASE_URL") or None,
        "api_key": _api_key(),
        "max_retries": 5,
        "timeout": row_timeout_s,
    }
    writer_client = AsyncOpenAI(**client_kwargs)
    verifier_client = AsyncOpenAI(**client_kwargs)
    tasks: set[asyncio.Task[dict[str, Any]]] = set()

    def _launch() -> None:
        nonlocal next_attempt
        task = asyncio.create_task(
            _build_one_row(
                attempt_idx=next_attempt,
                seed=int(args.seed),
                templates=templates,
                sat_balance=None if args.sat_balance is None else float(args.sat_balance),
                writer_client=writer_client,
                verifier_client=verifier_client,
                writer_model=str(args.writer_model),
                verifier_model=None if args.verifier_model in (None, "") else str(args.verifier_model),
                llm_consistency_check=bool(args.llm_consistency_check),
                row_timeout_s=row_timeout_s,
            )
        )
        tasks.add(task)
        next_attempt += 1

    try:
        while existing + accepted_new < target:
            while (
                len(tasks) < total_concurrency
                and next_attempt - first_attempt < max_attempts
            ):
                _launch()
            if not tasks:
                raise RuntimeError(f"no inflight tasks remain; drops={drop_counts.most_common(10)}")
            done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED, timeout=0.25)
            for task in done:
                if existing + accepted_new >= target:
                    try:
                        task.exception()
                    except BaseException:
                        pass
                    continue
                try:
                    row = task.result()
                    if not db._hard_text_ok(row):
                        drop_counts["hard_text_filter"] += 1
                        continue
                    if db._is_sat(row["clauses"]) != bool(row["satisfiable"]):
                        drop_counts["solver_label_mismatch"] += 1
                        continue
                    if bool(args.canonicalize):
                        row = canonicalize_record(row, source_tag="sat_production_generated")
                    split = db._choose_online_split(
                        row,
                        local_seen=existing + accepted_new + 1,
                        worker_target=target,
                        split_counts=split_counts,
                        split_targets=split_targets,
                    )
                    if split.startswith("eval_"):
                        row["raw"]["eval_split"] = split.removeprefix("eval_")
                        split_counts[split] += 1
                    line = json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n"
                    pending_lines[str(paths["pool"])].append(line)
                    pending_lines[str(paths[split])].append(line)
                    accepted_new += 1
                    if accepted_new % flush_every == 0:
                        db._flush_pending(pending_lines)
                except asyncio.TimeoutError:
                    drop_counts["row_timeout"] += 1
                except Exception as exc:
                    if _is_fatal_provider_error(exc):
                        raise RuntimeError(f"fatal provider error: {exc}") from exc
                    drop_counts[f"{type(exc).__name__}:{str(exc)[:80]}"] += 1
            now = time.time()
            if now - last_log >= 10.0:
                rate = accepted_new / max(now - started, 1e-9)
                drop_total = sum(drop_counts.values())
                drop_top = dict(drop_counts.most_common(5))
                print(
                    f"[sat-gpt-stream] kept={existing + accepted_new}/{target} "
                    f"new={accepted_new} inflight={len(tasks)} attempts={next_attempt} "
                    f"rows_per_s={rate:.3f} workers={workers} "
                    f"per_worker_concurrency={per_worker_concurrency} "
                    f"drops_total={drop_total} drop_top={drop_top}",
                    flush=True,
                )
                last_log = now
        db._flush_pending(pending_lines)
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await writer_client.close()
        await verifier_client.close()

    elapsed = time.time() - started
    total = _line_count(paths["pool"])
    return {
        "output_path": str(paths["pool"]),
        "streaming_outputs": {key: str(value) for key, value in paths.items()},
        "flush_every": flush_every,
        "phrasing_mode": "gpt_stream",
        "workers": workers,
        "per_worker_concurrency": per_worker_concurrency,
        "total_concurrency": total_concurrency,
        "row_timeout_s": row_timeout_s,
        "target": target,
        "existing": existing,
        "new_written": accepted_new,
        "written": total,
        "elapsed_s": elapsed,
        "rows_per_s": accepted_new / max(elapsed, 1e-9),
        "attempts_started": next_attempt,
        "drop_counts": dict(drop_counts),
    }


def generate_pool_gpt_streaming(args: Any) -> dict[str, Any]:
    """Run the SATBench GPT prompt generator with a straggler-free task queue."""
    return asyncio.run(_generate_async(args))
