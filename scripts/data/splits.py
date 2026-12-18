"""Freeze input-only manifests plus separate training annotations for the paper study."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.prepare import prepare_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {"config_path": str(args.config.resolve())}
    result = prepare_study(cfg)
    print(json.dumps({task: {split: {k: v[k] for k in ("n", "groups")}
                            for split, v in manifest["splits"].items()}
                      for task, manifest in result["tasks"].items()}, indent=2))


if __name__ == "__main__":
    main()
