"""Remove SATBench evaluation overlaps from the proposed text-RL training pool."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.training.text_pools import disjoint_sat_train, sat_pool_overlap, split_sat_train_dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    paths = [Path(cfg[key]) for key in ("train_path", "eval_path")]
    train, evaluation = [[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                         for path in paths]
    kept, audit = disjoint_sat_train(train, evaluation)
    output = Path(cfg["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in kept))
    result = {"config_path": str(args.config), "config": cfg, "audit": audit,
              "after_filter": sat_pool_overlap(kept, evaluation),
              "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in paths + [output]}}
    if cfg.get("dev_output_path"):
        training, dev, dev_audit = split_sat_train_dev(
            kept, validation_size=cfg["validation_size"], seed=cfg["split_seed"])
        for key, rows in (("train_output_path", training), ("dev_output_path", dev)):
            path = Path(cfg[key])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result["sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["dev_split"] = dev_audit
        result["train_vs_dev"] = sat_pool_overlap(training, dev)
        result["train_vs_test"] = sat_pool_overlap(training, evaluation)
    report = Path(cfg["audit_path"])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
