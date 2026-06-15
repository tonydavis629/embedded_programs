from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from embedded_programs.data.word_problems import (
    WORD_PROBLEM_COUNTS_PATH,
    WORD_PROBLEM_SUMMARY_PATH,
    prepare_word_problem_datasets,
)
from embedded_programs.runtime import setup_environment


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize math and physics word-problem datasets.")
    parser.add_argument("--force", action="store_true", help="Redownload raw files and rewrite normalized outputs.")
    args = parser.parse_args()

    setup_environment()
    counts = prepare_word_problem_datasets(force=args.force)
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"counts: {WORD_PROBLEM_COUNTS_PATH}")
    print(f"summary: {WORD_PROBLEM_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
