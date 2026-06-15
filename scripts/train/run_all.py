"""Run all 11 training combinations (3 models × tasks) sequentially.

Usage:
    uv run python scripts/train/run_all.py
    uv run python scripts/train/run_all.py --models gpt2 qwen --tasks arithmetic physics
    uv run python scripts/train/run_all.py --model gpt2 --task arithmetic
    uv run python scripts/train/run_all.py --seed 42
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"

MODELS = ["gpt2", "llama", "qwen"]
TASKS = ["arithmetic", "horn_clause", "physics", "physics_sci"]

# (model, task) -> training script path (relative to REPO_ROOT)
COMBOS = {
    ("gpt2", "arithmetic"):   "scripts/train/gpt2_arithmetic/train_gpt2_arithmetic.py",
    ("gpt2", "horn_clause"):  "scripts/train/gpt2_horn_clause/train_gpt2_horn_clause.py",
    ("gpt2", "physics"):      "scripts/train/gpt2_physics/train_gpt2_physics.py",
    ("gpt2", "physics_sci"):  "scripts/train/gpt2_physics/train_gpt2_physics_sci.py",
    ("llama", "arithmetic"):  "scripts/train/llama_arithmetic/train_llama_arithmetic.py",
    ("llama", "horn_clause"): "scripts/train/llama_horn_clause/train_llama_horn_clause.py",
    ("llama", "physics"):     "scripts/train/llama_physics/train_llama_physics.py",
    ("qwen", "arithmetic"):   "scripts/train/qwen_arithmetic/train_qwen_arithmetic.py",
    ("qwen", "horn_clause"):  "scripts/train/qwen_horn_clause/train_qwen_horn_clause.py",
    ("qwen", "physics"):      "scripts/train/qwen_physics/train_qwen_physics.py",
    ("qwen", "physics_sci"):  "scripts/train/qwen_physics/train_qwen_physics_sci.py",
}

# Domain names used by timestamped_results_dir() in each training script
RESULT_DOMAINS = {
    ("gpt2", "arithmetic"):   "gpt2_arithmetic",
    ("gpt2", "horn_clause"):  "gpt2_horn_clause",
    ("gpt2", "physics"):      "gpt2_physics",
    ("gpt2", "physics_sci"):  "gpt2_physics",       # shares domain with gpt2_physics
    ("llama", "arithmetic"):  "llama_arithmetic",
    ("llama", "horn_clause"): "llama_horn_clause",
    ("llama", "physics"):     "llama_physics",
    ("qwen", "arithmetic"):   "qwen_arithmetic",
    ("qwen", "horn_clause"):  "qwen_horn_clause",
    ("qwen", "physics"):      "qwen_physics",
    ("qwen", "physics_sci"):  "qwen_physics_sci",
}

RESULTS_FILENAME = "final_results.json"

# Key metrics to extract for the comparison table, per task.
# Each entry is (display_name, json_key) where json_key can use "." for nested access.
TASK_KEY_METRICS: dict[str, list[tuple[str, str]]] = {
    "arithmetic": [
        ("synth_train", "best_synth_train"),
        ("asdiv_test", "asdiv_test.exact_match"),
        ("gsm8k_test", "gsm8k_test.exact_match"),
        ("wp_test_avg", "wp_test_avg"),
        ("perplexity", "perplexity"),
    ],
    "horn_clause": [
        ("engine_acc", "engine_accuracy"),
        ("proofwriter_val", "proofwriter_validation.accuracy"),
        ("proofwriter_test", "proofwriter_test.accuracy"),
        ("synth_val", "synth_validation.accuracy"),
        ("perplexity", "perplexity_after"),
    ],
    "physics": [
        ("v=u+at", "v=u+at.exact_match"),
        ("s=ut+0.5at^2", "s=ut+0.5at^2.exact_match"),
        ("F=ma", "F=ma.exact_match"),
        ("p=mv", "p=mv.exact_match"),
        ("V=IR", "V=IR.exact_match"),
        ("real_wp", "real_wp.overall_accuracy"),
        ("perplexity", "perplexity"),
    ],
    "physics_sci": [
        ("F=ma", "F=ma.exact_match"),
        ("p=mv", "p=mv.exact_match"),
        ("V=IR", "V=IR.exact_match"),
        ("real_wp", "real_wp.overall_accuracy"),
        ("perplexity", "perplexity"),
    ],
}


def _nested_get(d: dict, dotted_key: str):
    """Get a value from a nested dict using dot-separated keys."""
    for part in dotted_key.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(part)
        if d is None:
            return None
    return d


def run_training(model: str, task: str, seed: int | None = None) -> dict:
    """Run a single model x task training and return the result summary."""
    script = REPO_ROOT / COMBOS[(model, task)]
    config = REPO_ROOT / f"scripts/train/configs/train_{model}_{task}.yaml"
    cmd = [sys.executable, str(script), "--config", str(config)]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    print(f"\n{'='*60}")
    print(f"  Running: {model} x {task}")
    print(f"  Script:  {script.relative_to(REPO_ROOT)}")
    print(f"  Config:  {config.relative_to(REPO_ROOT)}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(REPO_ROOT))

    domain = RESULT_DOMAINS[(model, task)]
    results_dir = RESULTS_ROOT / domain / "latest"

    summary = {
        "model": model,
        "task": task,
        "returncode": result.returncode,
        "results_dir": str(results_dir) if results_dir.exists() else None,
    }

    results_path = results_dir / RESULTS_FILENAME if results_dir.exists() else None
    if results_path and results_path.exists():
        with open(results_path) as f:
            summary["training_results"] = json.load(f)

    return summary


def generate_comparison_table(all_results: list[dict]) -> str:
    """Generate a markdown comparison table grouped by task."""
    lines = ["# Training Sweep Results", ""]

    # Group results by task
    by_task: dict[str, list[dict]] = {}
    for r in all_results:
        by_task.setdefault(r["task"], []).append(r)

    for task in TASKS:
        if task not in by_task:
            continue

        results = by_task[task]
        metrics = TASK_KEY_METRICS[task]
        display_names = [name for name, _ in metrics]

        lines.append(f"## {task}")
        lines.append("")

        header = "| Model | Status | " + " | ".join(display_names) + " |"
        sep = "|-------|--------|" + "|".join("-" * max(len(n), 8) + "-" for n in display_names) + "|"
        lines.append(header)
        lines.append(sep)

        for r in results:
            status = "pass" if r["returncode"] == 0 else "FAIL"
            tr = r.get("training_results", {})
            vals = []
            for _, key in metrics:
                v = _nested_get(tr, key)
                if isinstance(v, float):
                    vals.append(f"{v:.4f}")
                elif v is not None:
                    vals.append(str(v))
                else:
                    vals.append("-")
            lines.append(f"| {r['model']} | {status} | " + " | ".join(vals) + " |")

        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run all training combinations sequentially.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    tasks = [args.task] if args.task else args.tasks

    # Filter to valid combos only
    combos = [(m, t) for m in models for t in tasks if (m, t) in COMBOS]

    if not combos:
        print("No valid (model, task) combinations selected.")
        sys.exit(1)

    print(f"Running {len(combos)} training combinations: {combos}")

    all_results = []
    failed = []

    for model, task in combos:
        result = run_training(model, task, seed=args.seed)
        all_results.append(result)
        if result["returncode"] != 0:
            failed.append(f"{model}_{task}")

    # Write consolidated results
    summary_dir = RESULTS_ROOT / "train_sweep" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_path = summary_dir / f"train_results_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nConsolidated results: {summary_path}")

    table = generate_comparison_table(all_results)
    table_path = summary_dir / f"train_comparison_{ts}.md"
    with open(table_path, "w") as f:
        f.write(table)
    print(f"Comparison table: {table_path}")

    print(f"\n{'='*60}")
    if failed:
        print(f"  FAILED ({len(failed)}/{len(all_results)}): {', '.join(failed)}")
        sys.exit(1)
    else:
        print(f"  All {len(all_results)} training runs completed successfully.")


if __name__ == "__main__":
    main()
