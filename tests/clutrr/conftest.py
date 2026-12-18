from __future__ import annotations

from pathlib import Path

import pytest

from embedded_programs.clutrr.data import DATA_ROOT, load_task
from tests.resources import CLUTRR_RULES


@pytest.fixture(scope="session")
def clutrr():
    needed = [*CLUTRR_RULES, DATA_ROOT / "gen_train23_test2to10/train.csv"]
    if missing := [str(p) for p in needed if not Path(p).exists()]:
        pytest.skip(f"needs {', '.join(missing)}")
    return load_task("gen_train23_test2to10")
