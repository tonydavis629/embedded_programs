#!/usr/bin/env bash
# Recompute every number of the paper that has a record: the results table (per-example records)
# and the appendix controls (result summaries). CPU only; exits non-zero if a value differs.
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run python scripts/results/make_table.py
uv run python scripts/results/revision_macros.py
