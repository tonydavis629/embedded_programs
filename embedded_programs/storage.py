import fcntl
import json
import os
import shutil
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

from .constants import MODELS_ROOT, RESULTS_ROOT, RUN_WORKSPACE_ROOT


def timestamped_results_dir(domain: str) -> Path:
    """Create ``results/{domain}/YYYYMMDD_HHMMSS/`` and update a ``latest`` symlink."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_ROOT / domain / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = RESULTS_ROOT / domain / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(run_dir)
    return run_dir


def require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


@contextmanager
def acquire_run_lock(run_name: str, command: str) -> Iterator[None]:
    run_dir, _ = init_run_artifacts(run_name)
    lock_path = run_dir / ".run.lock"
    lock_handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_handle.seek(0)
            holder = lock_handle.read().strip() or "another process"
            raise RuntimeError(
                f"Run '{run_name}' is already active for {holder}. "
                f"Wait for it to finish before starting '{command}'."
            ) from None
        lock_handle.seek(0)
        lock_handle.truncate()
        lock_handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "command": command,
                    "argv": sys.argv,
                    "started_at": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
        )
        lock_handle.flush()
        yield
    finally:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        finally:
            lock_handle.close()


def init_run_artifacts(run_name: str) -> tuple[Path, Path]:
    run_dir = RUN_WORKSPACE_ROOT / run_name
    model_dir = MODELS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, model_dir


def phase_results_dir(run_dir: Path, phase_name: str) -> Path:
    path = RESULTS_ROOT / phase_name / run_dir.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def summary_results_dir(run_dir: Path) -> Path:
    path = RESULTS_ROOT / "summary" / run_dir.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_experiments_dir(run_name: str) -> Path:
    path = RESULTS_ROOT / "_runs" / run_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def phase_experiments_dir(run_name: str, phase_name: str) -> Path:
    path = RESULTS_ROOT / phase_name / run_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def summary_experiments_dir(run_name: str) -> Path:
    path = RESULTS_ROOT / "summary" / run_name
    path.mkdir(parents=True, exist_ok=True)
    return path


class _TeeStream:
    """Write to both the original stream and a log file."""

    def __init__(self, original, log_file):
        self._original = original
        self._log_file = log_file

    def write(self, data):
        self._original.write(data)
        self._log_file.write(data)
        self._log_file.flush()

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    def fileno(self):
        return self._original.fileno()

    def isatty(self):
        return self._original.isatty()


def setup_log_tee(run_dir: Path) -> Path:
    """Tee stdout/stderr to ``run_dir/train.log`` while keeping console output."""
    log_path = run_dir / "train.log"
    log_file = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    return log_path


def promote_checkpoint(source: Path, destination: Path) -> None:
    require_file(source, "trained checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
