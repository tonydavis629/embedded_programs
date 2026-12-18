"""Shared training clock, checkpoint selection and frozen-prediction evaluation."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import socket
import signal
import time

import torch

from embedded_programs.evaluation.calibration import confidence_metrics
from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.base_identity import verify_config as verify_base_config
from embedded_programs.evaluation.paper_study.budget_revision import verify_resume_config
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, training_labels, write_jsonl
from embedded_programs.evaluation.paper_study.protocol import Budget, ExampleStream, supervision_record, eligible_checkpoint, verify_resume, update_lr_scale
from embedded_programs.evaluation.paper_study.length_extension import load_extension
from embedded_programs.evaluation.paper_study.supervision import score_frozen


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def source_hashes(task):
    """Fingerprint the implementation used by both training and format pilots."""
    project = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(project.parent)): file_digest(p) for p in sorted(project.rglob('*.py'))}


def summarize(scored):
    """Metrics consume only frozen correctness and confidence, never an answer key."""
    result = {}
    for mode in sorted({r["readout"] for r in scored}):
        rows = [r for r in scored if r["readout"] == mode]
        result[mode] = confidence_metrics([r["conf"] for r in rows], [r["correct"] for r in rows])
        result[mode].update(truncated_rate=sum(r["truncated"] for r in rows) / len(rows),
                            valid_call_rate=sum(r["pred"] is not None for r in rows) / len(rows))
        if "length" in rows[0]:
            result[mode]["by_length"] = {str(length): confidence_metrics(
                [r["conf"] for r in rows if r["length"] == length],
                [r["correct"] for r in rows if r["length"] == length])
                for length in sorted({r["length"] for r in rows})}
    return result


def evaluate(backend, rows, *, cfg, manifest, split, directory, supervision):
    """Freeze every input-only prediction on disk before crossing the scoring boundary."""
    start = time.monotonic()
    # Every finished batch is appended to a partial file, so an interruption hours into a
    # large pool costs one batch rather than the whole pool. A resume replays only batches
    # taken over the same inputs at the same batch size, because greedy decoding and
    # confidence move with padding and grouping; earlier attempts' seconds carry over.
    partial = Path(directory) / f'{split}.predictions.partial.jsonl'
    pool, kept = digest([r['id'] for r in rows]), []
    predictions, done, prior = [], 0, 0.
    for line in partial.read_text().splitlines() if partial.exists() else []:
        record = json.loads(line)
        if (record['pool'], record['eval_batch'], record['offset']) != (pool, cfg['eval_batch'], done):
            break
        kept.append(line)
        predictions.extend(record['predictions'])
        done, prior = record['completed_inputs'], record['seconds']
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text(''.join(line + '\n' for line in kept))

    def report_progress(stage, completed):
        # Operational counts only: predictions stay frozen before any scoring.
        dump(Path(directory) / f'{split}.progress.json', {'split': split, 'stage': stage,
            'completed_inputs': completed, 'total_inputs': len(rows),
            'seconds': prior + time.monotonic() - start, 'updated_at': time.time()})
    report_progress('predicting', done)
    for offset in range(done, len(rows), cfg["eval_batch"]):
        batch = backend.predict(rows[offset:offset + cfg["eval_batch"]])
        predictions.extend(batch)
        completed = min(offset + cfg['eval_batch'], len(rows))
        with partial.open('a') as handle:
            handle.write(json.dumps({'pool': pool, 'eval_batch': cfg['eval_batch'], 'offset': offset,
                'completed_inputs': completed, 'seconds': prior + time.monotonic() - start,
                'predictions': batch}) + '\n')
        report_progress('predicting', completed)
    expected = {r["id"] for r in rows}
    for mode in {r["readout"] for r in predictions}:
        actual = [r["id"] for r in predictions if r["readout"] == mode]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("prediction coverage differs from the frozen input pool")
    path = Path(directory) / f"{split}.predictions.jsonl"
    entry = write_jsonl(path, predictions)
    partial.unlink()
    report_progress('scoring', len(rows))
    scored = score_frozen(path, manifest["splits"][split]["answers"]["path"], task=cfg["task"])
    write_jsonl(path.with_name(f"{split}.scored.jsonl"), scored)
    result = {"metrics": summarize(scored), "seconds": prior + time.monotonic() - start,
              "supervision": supervision, "predictions": entry, "split": split}
    dump(path.with_name(f"{split}.summary.json"), result)
    report_progress('complete', len(rows))
    return result


def checkpoint(backend, out, *, step, budget, supervision, cfg, marks, learning_rates):
    directory = out / "checkpoints" / f"step_{step:07d}"
    backend.save(directory)
    state = {"step": step, "budget": budget.state(), "optimizer": backend.optimizer.state_dict(),
             "torch_rng": torch.get_rng_state(), "random_rng": random.getstate(),
             "base_learning_rates": learning_rates}
    if str(cfg["device"]).startswith("cuda"):
        state["cuda_rng"] = torch.cuda.get_rng_state(cfg["device"])
    torch.save(state, directory / "training_state.pt")
    dump(directory / "metadata.json", {"step": step, "budget": budget.state(), "marks": marks,
                                       "supervision": supervision, "config_hash": digest(cfg)})
    dump(out / "latest_checkpoint.json", {"path": str(directory), "step": step})
    return directory


def run(cfg):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    supervision = supervision_record(cfg)
    if (out / "summary.json").exists():
        raise ValueError("run already finished; refusing to overwrite its results")
    if (out / "history.jsonl").exists() and not cfg.get("resume"):
        raise ValueError("unfinished run exists; explicitly resume its last checkpoint")
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    if cfg.get("gpu_memory_fraction"):
        # Shared GPUs: the caching allocator frees its cache before it passes this cap.
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"], cfg["device"])
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    train = load_inputs(manifest, "train")
    labels = training_labels(manifest, programs=cfg["supervision"]["program"] != "none")
    validation = sorted(load_inputs(manifest, "validation"), key=lambda r: digest(r["id"]))[:cfg["validation_limit"]]
    ledger_path = out / "accounting.json"
    ledger = {"step": 0, "active_operation": None, "evaluation_seconds": 0., "checkpoint_seconds": 0.,
              "checkpoints": [], "selection": [], "max_step_seconds": cfg.get("step_reserve_seconds", 1.)}
    directory = None
    resumed_from = None
    extended_from = None
    if cfg.get('extend_from') and not cfg.get('resume'):
        directory, ledger, extended_from = load_extension(cfg)
    if cfg.get("resume"):
        ledger = json.loads(ledger_path.read_text())
        previous = json.loads((out / "latest_checkpoint.json").read_text())
        verify_resume(ledger, checkpoint_step=previous["step"])
        directory = Path(previous["path"])
        previous_run = json.loads((out / "run.json").read_text())
        old_config = previous_run["config"]
        verify_resume_config(cfg, old_config, completed=previous_run['budget']['examples'])
        archive = out / 'resume_history' / f'{time.time_ns()}.json'
        dump(archive, previous_run)
        resumed_from = {'run_record': str(archive), 'sha256': file_digest(archive),
                        'step': previous['step'], 'checkpoint': str(directory)}
    record = {"pid": os.getpid(), "host": socket.gethostname(), "status": "loading",
              "config": cfg, "supervision": supervision, "manifest_hash": digest(manifest)}
    if resumed_from:
        record['resumed_from'] = resumed_from
    if extended_from:
        record['extended_from'] = extended_from
    dump(out / "run.json", record)
    print(json.dumps({"phase": cfg["phase"], "supervision": supervision, "train_rows": len(train),
                      "validation_rows": len(validation)}), flush=True)

    def begin_operation(name):
        ledger.update(active_operation=name, operation_started_at=time.time())
        dump(ledger_path, ledger)
        synchronize(cfg["device"])
        return time.monotonic()

    def end_operation(started, category=None):
        synchronize(cfg["device"])
        seconds = time.monotonic() - started
        if category:
            ledger[category] += seconds
        ledger.update(active_operation=None, operation_started_at=None)
        dump(ledger_path, ledger)
        return seconds

    started = begin_operation("loading")
    base_before = verify_base_config(cfg)
    backend = build_backend(cfg)
    record['base_checkpoint'] = verify_base_config(cfg) | {'stage': 'initialization',
        'before_loading_checked_at': base_before.get('checked_at')}
    # Capture the declared rates BEFORE restoring a decayed optimizer state.
    learning_rates = [group["lr"] for group in backend.optimizer.param_groups]
    step, best, best_path = 0, -1., None
    replay = None
    if cfg.get('lr_replay_history'):
        # The time schedule replays a source run's clock per update, so a slower (shared) GPU
        # keeps that run's learning rate against data: replay[k] is its clock before update k+1.
        entries = [e for e in map(json.loads, Path(cfg['lr_replay_history']).read_text().splitlines()) if 'budget' in e]
        replay = {0: entries[0]['budget']['initial_seconds']} | {
            e['step']: e['budget']['seconds'] + e['budget']['initial_seconds'] for e in entries}
        replay_cap = entries[0]['budget']['cap_seconds']
    budget = Budget(cfg["cap_seconds"], initial_seconds=cfg.get("upstream_seconds", 0),
                    data_marks=cfg.get("data_marks", [512 * 2 ** i for i in range(8)]),
                    clock_marks=cfg.get('clock_marks', []))
    if directory:
        backend.restore(directory)
        state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=False)
        backend.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["random_rng"])
        if "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], cfg["device"])
        budget = Budget.from_state(state["budget"])
        if extended_from:
            budget.cap_seconds = cfg['cap_seconds']
            budget.data_marks = cfg['data_marks']
            budget.emitted = [m for m in budget.emitted if not m.startswith('compute_')]
        else:
            # A verified shorter prefix changes future stopping marks only. Existing
            # checkpoint bytes and recorded costs retain their original budget.
            budget.data_marks = cfg.get('data_marks', budget.data_marks)
        budget.clock_marks = cfg.get('clock_marks', budget.clock_marks)
        learning_rates = state["base_learning_rates"]
        step = state["step"]
        if (out / "best_checkpoint.json").exists():
            previous = json.loads((out / "best_checkpoint.json").read_text())
            best, best_path = previous["validation_acc"], previous["path"]
    stop_after = cfg.get('stop_after_presentations', 10 ** 12)
    if stop_after <= 0 or stop_after < budget.examples:
        raise ValueError('presentation cap must be positive and cannot undo completed training')
    load_seconds = end_operation(started)
    budget.initial_seconds += load_seconds
    orders = None
    if cfg.get('example_order'):
        source = cfg['example_order']
        if file_digest(source['path']) != source['sha256']:
            raise ValueError('prescribed example order changed')
        prescribed = json.loads(Path(source['path']).read_text())
        if prescribed['training_ids_sha256'] != digest([r['id'] for r in train]):
            raise ValueError('prescribed order belongs to a different training pool')
        orders = prescribed['epochs']
    stream = ExampleStream(len(train), seed=cfg["seed"], seen=budget.examples, orders=orders)
    record.update(status="training", parameters=backend.parameter_counts(), load_seconds=load_seconds)
    record["backend"] = backend.runtime_metadata()
    record["source_hashes"] = source_hashes(cfg["task"])
    dump(out / "run.json", record)

    def save(marks):
        # A final or pause save can coincide with a clock/data boundary.
        marks = list(dict.fromkeys([m for c in ledger['checkpoints'] if c['step'] == step
                                   for m in c['marks']] + marks))
        started = begin_operation("checkpoint")
        path = checkpoint(backend, out, step=step, budget=budget, supervision=supervision,
                          cfg=cfg, marks=marks, learning_rates=learning_rates)
        item = {"step": step, "path": str(path), "seconds": budget.seconds + budget.initial_seconds,
                "examples": budget.examples, "marks": marks}
        # One set of weights can cross both a data boundary and a compute boundary.
        ledger["checkpoints"] = [c for c in ledger["checkpoints"] if c["path"] != str(path)] + [item]
        end_operation(started, "checkpoint_seconds")
        return item

    def select(item, mark):
        nonlocal best, best_path
        started = begin_operation("development_selection")
        backend.restore(item["path"])
        result_path = Path(item["path"]) / "validation.summary.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            result = evaluate(backend, validation, cfg=cfg, manifest=manifest, split="validation",
                              directory=item["path"], supervision=supervision)
        accuracy = result["metrics"]["soft" if cfg["method"] == "SPACE" else "text"]["acc"]
        ledger["selection"].append({"mark": mark, "path": item["path"], "step": item["step"],
                                     "seconds": item["seconds"], "validation_acc": accuracy})
        if accuracy > best:
            best, best_path = accuracy, item["path"]
            dump(out / "best_checkpoint.json", {"path": best_path, "validation_acc": best,
                                                 "step": item["step"], "supervision": supervision,
                                                 "seconds": item["seconds"]})
        # Restore current training weights if an unexpectedly long step exceeded a ceiling.
        latest = ledger["checkpoints"][-1]
        if latest["path"] != item["path"]:
            backend.restore(latest["path"])
        end_operation(started, "evaluation_seconds")

    # An initial snapshot is a valid fallback if a single unexpectedly long update
    # crosses a compute ceiling. Such post-ceiling weights are never used for that comparison.
    # A resumed step already has frozen weights, optimizer/RNG state and metadata.
    # Preserve that checkpoint; account for the new load in subsequent updates.
    if not directory:
        save(["initial"])
    paused = False

    def pause_after_step(signum, frame):
        nonlocal paused
        paused = True

    old_handler = signal.signal(signal.SIGTERM, pause_after_step)
    snapshot_steps = set(cfg.get('snapshot_steps', []))
    try:
        while True:
            selected_marks = {s["mark"] for s in ledger["selection"]}
            next_percent = next((p for p in (25, 50, 75, 100) if f"compute_{p}" not in selected_marks), None)
            if next_percent is None:
                break
            total = budget.seconds + budget.initial_seconds
            ceiling = budget.cap_seconds * next_percent / 100
            reserve = 1.25 * ledger["max_step_seconds"]
            final_step = (step >= cfg.get("max_steps", 10 ** 9) or budget.examples >= stop_after
                          or total >= cfg.get('stop_after_clock_seconds', math.inf))
            if paused:
                save(["paused"])
                record.update(status="paused", step=step, budget=budget.state(), heartbeat=time.time())
                dump(out / "run.json", record)
                return record
            if total + reserve >= ceiling or final_step:
                current = save([f"compute_{next_percent}"] if not final_step else ["pilot_final"])
                limit = budget.cap_seconds if final_step else ceiling
                choice = eligible_checkpoint(ledger["checkpoints"], limit)
                if choice is None:
                    raise ValueError("no checkpoint fits the compute ceiling, including initialization cost")
                select(choice, "pilot_final" if final_step else f"compute_{next_percent}")
                if final_step or next_percent == 100:
                    break
                continue
            next_mark = min([n for n in budget.data_marks if n > budget.examples] + [10 ** 12])
            count = min(cfg["batch_size"], next_mark - budget.examples, stop_after - budget.examples)
            if cfg.get("time_schedule", False):
                progress = min(1., total / budget.cap_seconds if replay is None else replay[step] / replay_cap)
                warmup = cfg.get("warmup_fraction", .02)
                scale = min(1., max(.05, progress / warmup)) * .5 * (1 + math.cos(math.pi * progress))
                for group, rate in zip(backend.optimizer.param_groups, learning_rates):
                    group["lr"] = rate * scale
            elif cfg.get('update_schedule'):
                scale = update_lr_scale(step, cfg['update_schedule'])
                for group, rate in zip(backend.optimizer.param_groups, learning_rates):
                    group['lr'] = rate * scale
            started = begin_operation("training")
            rows = [train[i] for i in stream.take(count)]
            stats = backend.step(rows, labels)
            synchronize(cfg["device"])
            seconds = time.monotonic() - started
            if any(not math.isfinite(float(stats[k])) for k in ("loss", "grad_norm") if k in stats):
                raise ValueError("non-finite training loss/gradient")
            step += 1
            # A faster full run can establish the common cutoff while this run
            # is still training. Reading this recording target never changes LR/data.
            if cfg.get('clock_marks_file') and Path(cfg['clock_marks_file']).exists():
                target = json.loads(Path(cfg['clock_marks_file']).read_text()).get('cutoff_seconds')
                budget.clock_marks = [target] if target is not None else []
            marks = budget.advance(seconds=seconds, examples=count, tokens=stats["tokens"])
            if step in snapshot_steps:
                marks.append('snapshot')
            ledger.update(step=step, max_step_seconds=max(seconds, ledger["max_step_seconds"]))
            item = {"step": step, "seconds": seconds, "budget": budget.state(), "marks": marks, **stats}
            with (out / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(item) + "\n")
            print(json.dumps(item), flush=True)
            end_operation(started)
            # Extra snapshots preserve completed updates; they do not split a
            # batch, run development selection, or consume the training RNG.
            if 'snapshot' in marks or any(m.startswith(("data_", "clock_")) for m in marks):
                save(marks)
            record.update(step=step, budget=budget.state(), heartbeat=time.time())
            dump(out / "run.json", record)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    final_results = {}
    if cfg.get("evaluate_final"):
        started = begin_operation("final_evaluation")
        backend.restore(best_path)
        for split in manifest["splits"]:
            if split.startswith("test"):
                final_results[split] = evaluate(backend, load_inputs(manifest, split), cfg=cfg, manifest=manifest,
                                               split=split, directory=out, supervision=supervision)
        end_operation(started, "evaluation_seconds")
    summary = {"config": cfg, "supervision": supervision, "parameters": backend.parameter_counts(),
               "backend": record["backend"], "source_hashes": record["source_hashes"],
               "base_checkpoint": record['base_checkpoint'],
               "manifest_hash": digest(manifest), "budget": budget.state(), "step": step,
               "best_validation_acc": best, "best_checkpoint": best_path,
               "evaluation_seconds": ledger["evaluation_seconds"], "checkpoint_seconds": ledger["checkpoint_seconds"],
               "selection": ledger["selection"], "results": final_results,
               "training_overrun_seconds": max(0., budget.seconds + budget.initial_seconds - budget.cap_seconds)}
    if extended_from:
        summary['extended_from'] = extended_from
    dump(out / "summary.json", summary)
    record.update(status="complete", completed_at=time.time())
    dump(out / "run.json", record)
    return summary
