"""Build the canonical SAT dataset from one YAML config.

All dataset generation, partitioning, and manifest logic lives in
``embedded_programs.sat.data.dataset_build``. This script is only the stable
command-line entry point.

Usage:
    uv run python scripts/data/sat/generate_training.py <yaml_config>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.config.cli import load_yaml_mapping, parse_config_path
from embedded_programs.sat.data.dataset_build import build_sat_dataset


def main(argv: list[str] | None = None) -> int:
    config_path = parse_config_path(argv, description=__doc__.splitlines()[0])
    config = load_yaml_mapping(config_path)
    manifest = build_sat_dataset(config, config_path=config_path)
    print(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
