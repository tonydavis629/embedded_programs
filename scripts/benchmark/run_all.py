"""Run all 9 benchmark combinations (3 models × 3 tasks).

Usage:
    uv run python scripts/benchmark/run_all.py
    uv run python scripts/benchmark/run_all.py --models gpt2 qwen --tasks arithmetic reasoning
    uv run python scripts/benchmark/run_all.py --model gpt2 --task arithmetic  # single run
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results" / "benchmark"

MODELS = ["gpt2", "llama", "qwen"]
TASKS = ["arithmetic", "physics", "reasoning"]

TASK_SCRIPTS = {
    "arithmetic": REPO_ROOT / "scripts/benchmark/benchmark_arithmetic.py",
    "physics": REPO_ROOT / "scripts/benchmark/benchmark_physics.py",
    "reasoning": REPO_ROOT / "scripts/benchmark/benchmark_reasoning.py",
}


def run_benchmark(model: str, task: str, seed: int | None = None) -> dict:
    """Run a single model×task benchmark and return the result summary."""
    script = TASK_SCRIPTS[task]
    cmd = [sys.executable, str(script), "--model", model]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    print(f"\n{'='*60}")
    print(f"  Running: {model} × {task}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(REPO_ROOT))

    # Find latest results directory
    results_dir = RESULTS_ROOT / f"{model}_{task}" / "latest"
    summary = {
        "model": model,
        "task": task,
        "returncode": result.returncode,
        "results_dir": str(results_dir) if results_dir.exists() else None,
    }

    # Load results if available
    for name in ["pretrained_eval.json", "training_results.json"]:
        path = results_dir / name if results_dir.exists() else None
        if path and path.exists():
            with open(path) as f:
                summary[name.replace(".json", "")] = json.load(f)

    return summary


def generate_comparison_table(all_results: list[dict]) -> str:
    """Generate a markdown comparison table from all results."""
    lines = ["# Benchmark Results", ""]

    # Pretrained baselines
    lines.append("## Pretrained (no finetuning)")
    lines.append("")
    lines.append("| Model | Task | Key Metric | Perplexity |")
    lines.append("|-------|------|-----------|------------|")
    for r in all_results:
        pre = r.get("pretrained_eval", {})
        task = r["task"]
        if task == "arithmetic":
            key = f"arith_exact={pre.get('arith_exact', 0):.3f}"
        elif task == "physics":
            key = f"avg_exact={pre.get('avg_exact_match', 0):.3f}"
        else:
            key = f"accuracy={pre.get('accuracy', 0):.3f}"
        ppl = f"{pre.get('ppl', 0):.1f}"
        lines.append(f"| {r['model']} | {task} | {key} | {ppl} |")

    lines.append("")

    # Finetuned results
    lines.append("## After Finetuning")
    lines.append("")
    lines.append("| Model | Task | Key Metric | Perplexity |")
    lines.append("|-------|------|-----------|------------|")
    for r in all_results:
        final = r.get("training_results", {})
        task = r["task"]
        if task == "arithmetic":
            key = f"synth_novel_exact={final.get('synth_novel_exact', 0):.3f}"
        elif task == "physics":
            key = f"avg_exact={final.get('avg_exact_match', 0):.3f}"
        else:
            key = f"accuracy={final.get('accuracy', 0):.3f}"
        ppl = f"{final.get('ppl', 0):.1f}"
        lines.append(f"| {r['model']} | {task} | {key} | {ppl} |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    # Singular aliases for single-combo convenience
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--task", choices=TASKS, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    tasks = [args.task] if args.task else args.tasks

    print(f"Running benchmarks: {len(models)} models × {len(tasks)} tasks = {len(models) * len(tasks)} combinations")

    all_results = []
    failed = []

    for model in models:
        for task in tasks:
            result = run_benchmark(model, task, seed=args.seed)
            all_results.append(result)
            if result["returncode"] != 0:
                failed.append(f"{model}_{task}")

    # Write consolidated results
    summary_dir = RESULTS_ROOT / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_path = summary_dir / f"benchmark_results_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nConsolidated results: {summary_path}")

    # Generate comparison table
    table = generate_comparison_table(all_results)
    table_path = summary_dir / f"benchmark_comparison_{ts}.md"
    with open(table_path, "w") as f:
        f.write(table)
    print(f"Comparison table: {table_path}")

    if failed:
        print(f"\nFailed benchmarks: {', '.join(failed)}")
        sys.exit(1)
    else:
        print(f"\nAll {len(all_results)} benchmarks completed successfully.")


if __name__ == "__main__":
    main()
