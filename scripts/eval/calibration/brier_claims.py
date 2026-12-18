"""Host-aware ownership for the shared Brier worker queue."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import threading
import time

HOST = socket.gethostname()
HEARTBEAT_INTERVAL = 30
HEARTBEAT_MAX_AGE = 600


def process_matches(pid, script, config=None):
    """Check a process only on this host; PIDs have no meaning across hosts."""
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return script.encode() in command and (config is None or Path(config).name.encode() in command)


def device_key(worker):
    return f"{worker.get('host', HOST)}:{worker['device']}"


def claim_alive(worker, config):
    """Trust fresh remote heartbeats and verify local PIDs against the worker command."""
    if worker.get('host', HOST) == HOST:
        return process_matches(worker['pid'], 'paper_brier_sampling.py', config)
    return time.time() - worker.get('heartbeat', worker.get('started', 0)) < HEARTBEAT_MAX_AGE


def read_claim(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class ClaimHeartbeat:
    """Refresh a claimed job while its model can be busy for many minutes."""

    def __init__(self, path):
        self.path = Path(path)
        self.worker = read_claim(path)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            self.worker['heartbeat'] = time.time()
            temporary = self.path.with_name(f'worker.{os.getpid()}.tmp')
            temporary.write_text(json.dumps(self.worker) + '\n')
            temporary.replace(self.path)
            self.stop.wait(HEARTBEAT_INTERVAL)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
