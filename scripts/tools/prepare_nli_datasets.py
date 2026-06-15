from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from embedded_programs.data.nli import NLI_COUNTS_PATH, NLI_SUMMARY_PATH, prepare_nli_datasets
from embedded_programs.runtime import setup_environment


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize NLI datasets for nli.py-style training.")
    parser.add_argument("--force", action="store_true", help="Redownload raw files and rewrite normalized outputs.")
    args = parser.parse_args()

    setup_environment()
    counts = prepare_nli_datasets(force=args.force)
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"counts: {NLI_COUNTS_PATH}")
    print(f"summary: {NLI_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
