import subprocess
import sys
import time
from pathlib import Path

if len(sys.argv) < 2:
    print("usage: watch_phase_markdown.py RUN_NAME", file=sys.stderr)
    sys.exit(1)

run_name = sys.argv[1]
phases = ["phase0", "phase1", "no_fine_tuning", "phase2", "random_control"]

while True:
    for phase in phases:
        result_path = Path(f"results/{phase}/{run_name}/results.json")
        legacy_layout_path = Path(f"results/{run_name}/{phase}/results.json")
        legacy_result_path = Path(f"results/{run_name}/{phase}_results.json")
        markdown_path = Path(f"experiments/{phase}/{run_name}/phase_summary.md")

        if not result_path.exists() and legacy_layout_path.exists():
            result_path = legacy_layout_path
        if not result_path.exists() and legacy_result_path.exists():
            result_path = legacy_result_path

        if result_path.exists() and (not markdown_path.exists() or result_path.stat().st_mtime > markdown_path.stat().st_mtime):
            subprocess.run(
                ["uv", "run", "python", "main.py", "phase-markdown", "--run-name", run_name, "--phase-name", phase],
                stdout=subprocess.DEVNULL,
            )

    result = subprocess.run(
        ["pgrep", "-f", f"main.py .*(phase0|phase1|phase2|random-control|run-spec) --run-name {run_name}"],
        capture_output=True,
    )
    any_running = result.returncode == 0

    summary_paths = [
        Path(f"results/summary/{run_name}/summary.json"),
        Path(f"results/{run_name}/summary/summary.json"),
        Path(f"results/{run_name}/summary.json"),
    ]
    if not any_running and any(p.exists() for p in summary_paths):
        break

    time.sleep(15)
