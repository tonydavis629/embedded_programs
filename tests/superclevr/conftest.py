import json
from pathlib import Path

import pytest


CLEVR = Path("data/clevr/CLEVR_v1.0")


@pytest.fixture(scope="session")
def val_questions():
    if not (CLEVR / "questions/CLEVR_val_questions.json").exists():
        pytest.skip(f"needs {CLEVR}")
    with (CLEVR / "questions/CLEVR_val_questions.json").open() as f:
        return json.load(f)["questions"]


@pytest.fixture(scope="session")
def val_scenes():
    if not (CLEVR / "scenes/CLEVR_val_scenes.json").exists():
        pytest.skip(f"needs {CLEVR}")
    with (CLEVR / "scenes/CLEVR_val_scenes.json").open() as f:
        return json.load(f)["scenes"]

