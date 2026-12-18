"""Run a declared paper-study job with shared data, supervision labels and compute accounting."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.engine import dump, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg.update(config_path=str(args.config.resolve()), resume=args.resume or cfg.get('resume', False))
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "process.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(cfg)
        except Exception:
            failed_at = time.time()
            ledger = json.loads((out / "accounting.json").read_text()) if (out / "accounting.json").exists() else {}
            record = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
            partial = (failed_at - ledger["operation_started_at"]
                       if ledger.get("operation_started_at") is not None else 0.)
            dump(out / "failure.json", {"config": cfg, "supervision": record.get("supervision"),
                 "failed_at": failed_at, "traceback": traceback.format_exc(),
                 "completed_budget": record.get("budget"), "interrupted_operation": ledger.get("active_operation"),
                 "interrupted_operation_wall_seconds": partial})
            record.update(status="failed", failed_at=failed_at)
            dump(out / "run.json", record)
            raise


if __name__ == "__main__":
    main()
