"""Shared plotting utilities for training runs.

Generates loss-curve and eval-metric plots from JSONL log files produced by
training scripts.  Uses the ``Agg`` backend so plots render without a display.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOT_EVERY: int = 250

# Allowlist: only plot high-level summary metrics in eval curves.
# Excludes per-equation (eq0_exact, ...) and per-operation (synth_train_add_exact, ...)
# breakdowns so plots stay readable.
_SUMMARY_EVAL_KEYS = {
    # Overall accuracy
    "accuracy", "avg_exact_match", "novel_avg_exact_match",
    "synth_avg_exact_match", "synth_novel_avg_exact_match", "exact_match",
    # Train vs novel splits
    "train_exact_match", "novel_exact_match",
    "train_exact", "novel_exact",
    "train_digit", "novel_digit",
    "synth_train", "synth_novel",
    "synth_train_digit", "synth_novel_digit",
    "arith_exact", "arith_digit", "arith_novel_exact", "arith_novel_digit",
    "multi_op_train_exact", "multi_op_novel_exact",
    # Per-domain in multi-task
    "arith_exact_match", "arith_digit_accuracy",
    "kin_exact_match", "kin_digit_accuracy",
    # Router / classifier / encoder accuracy
    "router_acc", "op_accuracy", "enc_acc",
    # Reasoning
    "extraction_accuracy", "solver_accuracy",
    "pos_acc", "neg_acc",
    # ASDIV
    "asdiv_val_exact", "asdiv_val_digit",
    "asdiv_val_op_acc",
    # Word-problem splits
    "wp_train", "wp_novel",
}

# Per-equation keys that get their own detail plot
_PER_EQ_PREFIX = "eq"


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def plot_loss_curves(metrics_jsonl: Path, output_dir: Path) -> None:
    """Read *train_metrics.jsonl* and plot all loss fields vs step."""
    records = _read_jsonl(metrics_jsonl)
    if not records:
        return

    steps = [r["step"] for r in records]
    _skip = {"step", "lr", "loss", "lm_loss", "beta", "lm_lr", "interface_lr"}
    loss_keys = [
        k for k in records[0]
        if k not in _skip and isinstance(records[0][k], (int, float))
    ]
    if not loss_keys:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    for key in loss_keys:
        values = [r.get(key, float("nan")) for r in records]
        ax.plot(steps, values, label=key, alpha=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss Curves — {metrics_jsonl.parent.name}")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_eval_curves(eval_jsonl: Path, output_dir: Path) -> None:
    """Read *eval_probe.jsonl* and plot accuracy + perplexity (dual y-axis)."""
    records = _read_jsonl(eval_jsonl)
    if not records:
        return

    steps = [r["step"] for r in records]

    acc_keys = [
        k for k in records[0]
        if k in _SUMMARY_EVAL_KEYS
        and isinstance(records[0][k], (int, float))
    ]
    ppl_values = [r.get("ppl", float("nan")) for r in records] if "ppl" in records[0] else None

    fig, ax1 = plt.subplots(figsize=(10, 6))

    for key in acc_keys:
        values = [r.get(key, float("nan")) for r in records]
        ax1.plot(steps, values, marker="o", markersize=4, label=key, alpha=0.8)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Accuracy / Metric")
    ax1.legend(loc="upper left", fontsize="small")
    ax1.grid(True, alpha=0.3)

    if ppl_values:
        ax2 = ax1.twinx()
        ax2.plot(steps, ppl_values, marker="o", markersize=4, label="ppl", color="tab:red", linestyle="--", alpha=0.7)
        ax2.set_ylabel("Perplexity")
        ax2.legend(loc="upper right", fontsize="small")

    ax1.set_title(f"Eval Curves — {eval_jsonl.parent.name}")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "eval_curves.png", dpi=150)
    plt.close(fig)

    # Per-equation detail plot (if per-equation keys exist)
    _plot_per_equation_detail(records, steps, output_dir, eval_jsonl.parent.name)


def _plot_per_equation_detail(
    records: list[dict], steps: list[int], output_dir: Path, phase_name: str
) -> None:
    """Plot per-equation exact-match accuracy over training steps."""
    # Discover per-equation keys: eq0_exact, eq2_exact, eq0_synth_exact, etc.
    eq_exact_keys = sorted(
        k for k in records[0]
        if k.startswith(_PER_EQ_PREFIX) and k.endswith("_exact")
        and isinstance(records[0][k], (int, float))
    )
    if not eq_exact_keys:
        return

    # Try to map equation IDs to human-readable names
    try:
        from embedded_programs.compiled_models.physics.physics import EQ_NAMES
    except ImportError:
        EQ_NAMES = {}

    # Split into regular and synth keys
    regular_keys = [k for k in eq_exact_keys if "_synth_" not in k]
    synth_keys = [k for k in eq_exact_keys if "_synth_" in k]

    def _eq_label(key: str) -> str:
        """Extract equation ID from key like 'eq2_exact' and return a label."""
        parts = key.split("_")
        eq_id_str = parts[0].replace("eq", "")
        try:
            eq_id = int(eq_id_str)
            name = EQ_NAMES.get(eq_id, f"eq{eq_id}")
            return name
        except ValueError:
            return key

    # Plot regular per-equation accuracy
    if regular_keys:
        fig, ax = plt.subplots(figsize=(12, 7))
        for key in regular_keys:
            values = [r.get(key, float("nan")) for r in records]
            label = _eq_label(key)
            ax.plot(steps, values, marker=".", markersize=3, label=label, alpha=0.8)
        ax.set_xlabel("Step")
        ax.set_ylabel("Exact Match")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Per-Equation Accuracy — {phase_name}")
        ax.legend(fontsize="x-small", ncol=2, loc="upper left")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "per_equation_accuracy.png", dpi=150)
        plt.close(fig)

    # Plot synth per-equation accuracy (if available)
    if synth_keys:
        fig, ax = plt.subplots(figsize=(12, 7))
        for key in synth_keys:
            values = [r.get(key, float("nan")) for r in records]
            label = _eq_label(key.replace("_synth_", "_")) + " (synth)"
            ax.plot(steps, values, marker=".", markersize=3, label=label, alpha=0.8)
        ax.set_xlabel("Step")
        ax.set_ylabel("Exact Match")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Per-Equation Synth Accuracy — {phase_name}")
        ax.legend(fontsize="x-small", ncol=2, loc="upper left")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "per_equation_synth_accuracy.png", dpi=150)
        plt.close(fig)


def plot_training_summary(results_dir: Path) -> None:
    """Auto-discover JSONL logs under *results_dir* and generate plots.

    Produces per-phase plots plus a combined summary when multiple phases
    are present.
    """
    metrics_files = sorted(results_dir.rglob("train_metrics.jsonl"))
    eval_files = sorted(results_dir.rglob("eval_probe.jsonl"))

    # Per-phase plots
    for mf in metrics_files:
        plot_loss_curves(mf, mf.parent)
    for ef in eval_files:
        plot_eval_curves(ef, ef.parent)

    # Combined summary across phases
    if len(metrics_files) > 1:
        _plot_combined_losses(metrics_files, results_dir)

    if len(eval_files) > 1:
        _plot_combined_evals(eval_files, results_dir)


def _plot_combined_losses(metrics_files: list[Path], output_dir: Path) -> None:
    _skip = {"step", "lr", "loss", "lm_loss", "beta", "lm_lr", "interface_lr"}

    # Collect (global_step, value) pairs per loss key across all phases
    series: dict[str, tuple[list[int], list[float]]] = {}
    global_step = 0
    boundaries: list[int] = []

    for mf in metrics_files:
        records = _read_jsonl(mf)
        if not records:
            continue
        keys = [k for k in records[0] if k not in _skip and isinstance(records[0][k], (int, float))]
        for r in records:
            step = global_step + r["step"]
            for key in keys:
                if key not in series:
                    series[key] = ([], [])
                series[key][0].append(step)
                series[key][1].append(r.get(key, float("nan")))
        global_step += records[-1]["step"] if records else 0
        boundaries.append(global_step)

    if not series:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    for key, (steps, values) in series.items():
        ax.plot(steps, values, label=key, alpha=0.8)

    for b in boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlabel("Global Step")
    ax.set_ylabel("Loss")
    ax.set_title("Combined Loss Curves")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "combined_loss_curves.png", dpi=150)
    plt.close(fig)


def _plot_combined_evals(eval_files: list[Path], output_dir: Path) -> None:
    """Plot continuous eval curves across all phases.

    Instead of one series per phase, metrics with the same key are merged
    into a single continuous line across phase boundaries.
    """
    # Collect (global_step, value) pairs per metric key across all phases
    series: dict[str, tuple[list[int], list[float]]] = {}
    eq_series: dict[str, tuple[list[int], list[float]]] = {}
    synth_eq_series: dict[str, tuple[list[int], list[float]]] = {}
    global_step = 0
    boundaries: list[int] = []

    for ef in eval_files:
        records = _read_jsonl(ef)
        if not records:
            continue
        summary_keys = [k for k in records[0] if k in _SUMMARY_EVAL_KEYS and isinstance(records[0][k], (int, float))]
        eq_keys = [k for k in records[0]
                    if k.startswith(_PER_EQ_PREFIX) and k.endswith("_exact")
                    and "_synth_" not in k
                    and isinstance(records[0][k], (int, float))]
        synth_keys = [k for k in records[0]
                    if k.startswith(_PER_EQ_PREFIX) and k.endswith("_exact")
                    and "_synth_" in k
                    and isinstance(records[0][k], (int, float))]

        for r in records:
            step = global_step + r["step"]
            for key in summary_keys:
                if key not in series:
                    series[key] = ([], [])
                series[key][0].append(step)
                series[key][1].append(r.get(key, float("nan")))
            for key in eq_keys:
                if key not in eq_series:
                    eq_series[key] = ([], [])
                eq_series[key][0].append(step)
                eq_series[key][1].append(r.get(key, float("nan")))
            for key in synth_keys:
                if key not in synth_eq_series:
                    synth_eq_series[key] = ([], [])
                synth_eq_series[key][0].append(step)
                synth_eq_series[key][1].append(r.get(key, float("nan")))

        global_step += records[-1]["step"] if records else 0
        boundaries.append(global_step)

    if not series:
        return

    # Summary plot
    fig, ax = plt.subplots(figsize=(12, 6))
    for key, (steps, values) in series.items():
        ax.plot(steps, values, marker="o", markersize=3, label=key, alpha=0.8)

    for b in boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.4)

    ax.set_xlabel("Global Step")
    ax.set_ylabel("Accuracy")
    ax.set_title("Combined Eval Curves")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "combined_eval_curves.png", dpi=150)
    plt.close(fig)

    # Per-equation detail plot across phases
    _plot_combined_per_eq(eq_series, boundaries, output_dir, "combined_per_equation_accuracy.png",
                          "Combined Per-Equation Accuracy")
    if synth_eq_series:
        _plot_combined_per_eq(synth_eq_series, boundaries, output_dir, "combined_per_equation_synth_accuracy.png",
                              "Combined Per-Equation Synth Accuracy")


def _plot_combined_per_eq(
    eq_series: dict[str, tuple[list[int], list[float]]],
    boundaries: list[int],
    output_dir: Path,
    filename: str,
    title: str,
) -> None:
    """Plot per-equation accuracy across all phases."""
    if not eq_series:
        return

    try:
        from embedded_programs.compiled_models.physics.physics import EQ_NAMES
    except ImportError:
        EQ_NAMES = {}

    def _eq_label(key: str) -> str:
        parts = key.split("_")
        eq_id_str = parts[0].replace("eq", "")
        try:
            eq_id = int(eq_id_str)
            return EQ_NAMES.get(eq_id, f"eq{eq_id}")
        except ValueError:
            return key

    fig, ax = plt.subplots(figsize=(14, 7))
    for key in sorted(eq_series.keys()):
        steps, values = eq_series[key]
        label = _eq_label(key)
        ax.plot(steps, values, marker=".", markersize=3, label=label, alpha=0.8)

    for b in boundaries[:-1]:
        ax.axvline(b, color="gray", linestyle=":", alpha=0.4)

    ax.set_xlabel("Global Step")
    ax.set_ylabel("Exact Match")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title)
    ax.legend(fontsize="x-small", ncol=2, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150)
    plt.close(fig)
