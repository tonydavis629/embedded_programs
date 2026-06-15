#!/bin/bash
# Run all 9 baseline benchmarks sequentially.
# Skip any that already have results (check for training_results.json in latest/).
#
# Usage: bash scripts/benchmark/run_all_sequential.sh
#        bash scripts/benchmark/run_all_sequential.sh 2>&1 | tee benchmark_run.log

set -e
cd "$(dirname "$0")/../.."

MODELS="gpt2 llama qwen"
TASKS_SCRIPTS="arithmetic:scripts/benchmark/benchmark_arithmetic.py physics:scripts/benchmark/benchmark_physics.py reasoning:scripts/benchmark/benchmark_reasoning.py"

for task_script in $TASKS_SCRIPTS; do
    task="${task_script%%:*}"
    script="${task_script#*:}"
    for model in $MODELS; do
        results_dir="results/benchmark/${model}_${task}/latest"
        if [ -f "${results_dir}/training_results.json" ]; then
            echo "=== SKIP: ${model} × ${task} (already has results) ==="
            continue
        fi
        echo ""
        echo "============================================================"
        echo "  START: ${model} × ${task}  $(date)"
        echo "============================================================"
        uv run python "$script" --model "$model" || {
            echo "FAILED: ${model} × ${task} at $(date)"
            continue
        }
        echo "  DONE: ${model} × ${task}  $(date)"
    done
done

echo ""
echo "============================================================"
echo "  ALL BENCHMARKS COMPLETE  $(date)"
echo "============================================================"
