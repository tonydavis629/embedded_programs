"""Run all ablation benchmark combinations (3 models x 3 tasks + qwen_logic).

Usage:
    uv run python scripts/ablation/run_all.py
    uv run python scripts/ablation/run_all.py --models gpt2 qwen --tasks arithmetic reasoning
    uv run python scripts/ablation/run_all.py --model qwen --task physics
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results" / "ablation"

MODELS = ["gpt2", "llama", "qwen"]
TASKS = ["arithmetic", "physics", "reasoning"]

TASK_SCRIPTS = {
    "arithmetic": REPO_ROOT / "scripts/ablation/ablation_arithmetic.py",
    "physics": REPO_ROOT / "scripts/ablation/ablation_physics.py",
    "reasoning": REPO_ROOT / "scripts/ablation/ablation_reasoning.py",
    "logic": REPO_ROOT / "scripts/ablation/ablation_logic.py",
}

CONFIG_DIR = REPO_ROOT / "scripts/ablation/configs"


def get_config_path(model: str, task: str) -> Path:
    return CONFIG_DIR / f"ablation_{model}_{task}.yaml"


def run_ablation(model: str, task: str, seed: int | None = None) -> dict:
    """Run a single model x task ablation and return the result summary."""
    script = TASK_SCRIPTS[task]
    config = get_config_path(model, task)

    cmd = [sys.executable, str(script)]
    if task == "logic":
        # Logic is Qwen-only, no --model flag
        cmd.extend(["--config", str(config)])
    else:
        cmd.extend(["--model", model, "--config", str(config)])

    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    print(f"\n{'='*60}")
    print(f"  Ablation: {model} x {task}")
    print(f"  Config:   {config}")
    print(f"  Command:  {' '.join(cmd)}")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(REPO_ROOT))

    summary = {
        "model": model,
        "task": task,
        "ablation": "trainable_solver",
        "returncode": result.returncode,
        "config": str(config),
    }

    # Find latest results
    results_dir = RESULTS_ROOT / f"{model}_{task}"
    if results_dir.exists():
        # Look for most recent timestamped subdir
        subdirs = sorted(results_dir.iterdir(), reverse=True)
        for subdir in subdirs:
            final = subdir / "final_results.json"
            if final.exists():
                with open(final) as f:
                    summary["results"] = json.load(f)
                summary["results_dir"] = str(subdir)
                break

    return summary


def generate_comparison_table(all_results: list[dict]) -> str:
    """Generate a markdown comparison table from ablation results."""
    lines = [
        "# Ablation Results: Trainable Solver Replacement",
        "",
        "Full hybrid architecture with random trainable solver weights",
        "instead of analytically compiled ones.",
        "",
        "| Model | Task | Key Metric | Perplexity | Solver Params |",
        "|-------|------|-----------|------------|---------------|",
    ]

    for r in all_results:
        res = r.get("results", {})
        task = r["task"]
        model = r["model"]
        solver_params = res.get("solver_param_count", "N/A")

        if task == "arithmetic":
            key = f"arith_novel_exact={res.get('arith_novel_exact', 0):.3f}"
        elif task == "physics":
            key = f"avg_exact={res.get('avg_exact_match', 0):.3f}"
        elif task in ("reasoning", "logic"):
            key = f"pw_accuracy={res.get('pw_accuracy', 0):.3f}"
        else:
            key = "N/A"

        ppl = f"{res.get('perplexity', 0):.1f}" if "perplexity" in res else "N/A"
        sp = f"{solver_params:,}" if isinstance(solver_params, (int, float)) else str(solver_params)
        lines.append(f"| {model} | {task} | {key} | {ppl} | {sp} |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS + ["logic"], default=TASKS)
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--task", choices=TASKS + ["logic"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--include-logic", action="store_true",
                        help="Include qwen_logic ablation (in addition to base tasks)")
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    tasks = [args.task] if args.task else args.tasks

    # Build run list
    runs = []
    for model in models:
        for task in tasks:
            if task == "logic" and model != "qwen":
                continue  # Logic is Qwen-only
            runs.append((model, task))

    if args.include_logic and ("qwen", "logic") not in runs:
        runs.append(("qwen", "logic"))

    print(f"Running {len(runs)} ablation combinations")

    all_results = []
    failed = []

    for model, task in runs:
        result = run_ablation(model, task, seed=args.seed)
        all_results.append(result)
        if result["returncode"] != 0:
            failed.append(f"{model}_{task}")

    # Write consolidated results
    summary_dir = RESULTS_ROOT / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_path = summary_dir / f"ablation_results_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nConsolidated results: {summary_path}")

    # Generate comparison table
    table = generate_comparison_table(all_results)
    table_path = summary_dir / f"ablation_comparison_{ts}.md"
    with open(table_path, "w") as f:
        f.write(table)
    print(f"Comparison table: {table_path}")

    if failed:
        print(f"\nFailed ablations: {', '.join(failed)}")
        sys.exit(1)
    else:
        print(f"\nAll {len(all_results)} ablations completed successfully.")


if __name__ == "__main__":
    main()
