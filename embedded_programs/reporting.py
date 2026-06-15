import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from embedded_programs.config import ExperimentConfig
from embedded_programs.constants import HF_HOME, LANGUAGE_CHUNK_ROOT, RESULTS_ROOT
from embedded_programs.storage import phase_experiments_dir, phase_results_dir, summary_experiments_dir, summary_results_dir


def plot_training_curves(run_dir: Path, phase_name: str) -> None:
    metrics_path = phase_results_dir(run_dir, phase_name) / "train_metrics.jsonl"
    if not metrics_path.exists():
        return
    steps: list[int] = []
    losses: list[float] = []
    lm_losses: list[float] = []
    arith_losses: list[float] = []
    lm_lrs: list[float] = []
    interface_lrs: list[float] = []
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            steps.append(record["step"])
            losses.append(record["loss"])
            lm_losses.append(record["lm_loss"])
            arith_losses.append(record.get("arith_loss", 0.0))
            lm_lrs.append(record.get("lm_lr", record.get("lr", 0.0)))
            interface_lrs.append(record.get("interface_lr", record.get("lr", 0.0)))
    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses, label="total loss")
    plt.plot(steps, lm_losses, label="lm loss")
    if any(value > 0.0 for value in arith_losses):
        plt.plot(steps, arith_losses, label="arithmetic focus loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"{phase_name} training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase_results_dir(run_dir, phase_name) / "loss_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(steps, lm_lrs, label="lm lr")
    if any(abs(interface_lr - lm_lr) > 0.0 for interface_lr, lm_lr in zip(interface_lrs, lm_lrs)):
        plt.plot(steps, interface_lrs, label="interface lr")
    plt.xlabel("Step")
    plt.ylabel("Learning rate")
    plt.title(f"{phase_name} learning rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase_results_dir(run_dir, phase_name) / "lr_curve.png", dpi=180)
    plt.close()


def plot_carry_accuracy(run_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    buckets = ["0", "1-3", "4-6", "7+"]
    x = np.arange(len(buckets))
    plt.figure(figsize=(10, 6))
    width = 0.25
    for idx, (label, metrics) in enumerate(results.items()):
        values = [metrics["carry_accuracy"].get(bucket, 0.0) for bucket in buckets]
        plt.bar(x + idx * width, values, width=width, label=label)
    plt.xticks(x + width, buckets)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Carry bucket")
    plt.ylabel("Exact-match accuracy")
    plt.title("Arithmetic accuracy by carry complexity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(summary_results_dir(run_dir) / "carry_accuracy.png", dpi=180)
    plt.close()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def append_phase_summary(run_dir: Path, title: str, lines: list[str]) -> Path:
    summary_path = summary_experiments_dir(run_dir.name) / "progress_notes.md"
    is_new = not summary_path.exists()
    timestamp = datetime.now(UTC).isoformat()
    with summary_path.open("a", encoding="utf-8") as handle:
        if is_new:
            handle.write(f"# Phase Summaries: {run_dir.name}\n\n")
        handle.write(f"## {title}\n\n")
        handle.write(f"- Time: {timestamp}\n")
        for line in lines:
            handle.write(f"- {line}\n")
        handle.write("\n")
    print(f"[{timestamp}] {title}: {' | '.join(lines)}", flush=True)
    return summary_path


def phase_result_title(phase_name: str) -> str:
    return {
        "phase0": "Phase 0",
        "phase1": "Phase 1",
        "phase2": "Phase 2",
        "random_control": "Random Control",
        "no_fine_tuning": "No Fine-Tuning Check",
    }.get(phase_name, phase_name.replace("_", " ").title())


def arithmetic_summary_line(metrics: dict[str, Any]) -> str:
    return (
        f"Arithmetic exact match {metrics['exact_match']:.3f}, "
        f"digit accuracy {metrics['digit_accuracy']:.3f}."
    )


def phase_metrics_lines(metrics: dict[str, Any]) -> list[str]:
    lines = [
        f"Validation perplexity {metrics['perplexity']:.3f}; LAMBADA accuracy {metrics['lambada_accuracy']:.3f}.",
        arithmetic_summary_line(metrics["arithmetic"]),
    ]
    if "novel_templates" in metrics:
        lines.append(f"Novel templates: {arithmetic_summary_line(metrics['novel_templates'])}")
    if "distractor" in metrics:
        lines.append(f"Distractor prompts: {arithmetic_summary_line(metrics['distractor'])}")
    return lines


def phase_result_lines(phase_name: str, payload: dict[str, Any]) -> list[str]:
    if phase_name == "phase0":
        verification = payload["spirit20_verification"]
        return [
            f"Spirit-20 exact match {verification['exact_match']:.3f} over {verification['cases']} random additions.",
            f"Frozen GPT-2 validation perplexity on WikiText-103: {payload['gpt2_wikitext103_validation_ppl']:.3f}.",
        ]
    lines = phase_metrics_lines(payload)
    checkpoint = payload.get("checkpoint")
    if checkpoint:
        lines.append(f"Checkpoint: {checkpoint}.")
    return lines


def write_phase_markdown(run_dir: Path, phase_name: str, payload: dict[str, Any]) -> Path:
    path = phase_experiments_dir(run_dir.name, phase_name) / "phase_summary.md"
    title = phase_result_title(phase_name)
    lines = phase_result_lines(phase_name, payload)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}: {run_dir.name}\n\n")
        handle.write(f"Updated: {datetime.now(UTC).isoformat()}\n\n")
        handle.write("## Summary\n\n")
        for line in lines:
            handle.write(f"- {line}\n")
        handle.write("\n## Raw Results\n\n")
        handle.write("```json\n")
        handle.write(json.dumps(payload, indent=2))
        handle.write("\n```\n")
    return path


def save_phase_result(run_dir: Path, phase_name: str, payload: dict[str, Any]) -> Path:
    result_path = phase_results_dir(run_dir, phase_name) / "results.json"
    write_json(result_path, payload)
    write_phase_markdown(run_dir, phase_name, payload)
    return result_path


def load_phase_result(run_dir: Path, phase_name: str) -> dict[str, Any] | None:
    candidates = [
        phase_results_dir(run_dir, phase_name) / "results.json",
        RESULTS_ROOT / run_dir.name / phase_name / "results.json",
        run_dir / f"{phase_name}_results.json",
        RESULTS_ROOT / run_dir.name / f"{phase_name}_results.json",
    ]
    for result_path in candidates:
        if result_path.exists():
            return read_json(result_path)
    return None


def write_run_setup_summary(run_dir: Path, config: ExperimentConfig) -> None:
    setup_note = summary_experiments_dir(run_dir.name) / "progress_notes.md"
    if setup_note.exists():
        return
    append_phase_summary(
        run_dir,
        "Run Setup",
        [
            "Language training data: Hugging Face WikiText-103 raw train split.",
            f"HF dataset cache: {HF_HOME / 'datasets'}.",
            f"Tokenized chunk cache: {LANGUAGE_CHUNK_ROOT}.",
            "Arithmetic data is generated synthetically in memory by MixedBatchGenerator.",
            f"Fast schedule: phase1={config.phase1.total_steps}, phase2={config.phase2.total_steps}, random_control={config.random_control.total_steps} steps.",
        ],
    )


def write_experiment_log(run_dir: Path, config: ExperimentConfig, results: dict[str, Any], started_at: str) -> Path:
    log_path = summary_experiments_dir(run_dir.name) / "experiment_summary.md"
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Experiment Log: {run_dir.name}\n\n")
        handle.write(f"Started: {started_at}\n\n")
        handle.write("## Config\n\n")
        handle.write("```json\n")
        handle.write(json.dumps(asdict(config), indent=2))
        handle.write("\n```\n\n")
        handle.write("## Results\n\n")
        handle.write("```json\n")
        handle.write(json.dumps(results, indent=2))
        handle.write("\n```\n")
    return log_path
