"""Correctness minus a Brier penalty on the model's written confidence."""
import re

CONF_RE = re.compile(r"^\s*Confidence:\s*([01](?:\.\d+)?|\.\d+)\s*$", re.M)
CONFIDENCE_INSTRUCTION = (
    "Then write one last line of the form `Confidence: 0.xx`, your probability "
    "from 0 to 1 that the answer is correct."
)


def parse_confidence(text: str) -> float | None:
    """Read the last complete confidence line; malformed or missing lines have no value."""
    matches = CONF_RE.findall(text)
    return min(1.0, max(0.0, float(matches[-1]))) if matches else None


def rlcr_reward(correct, conf, *, missing=0.5) -> float:
    """A proper score in [-1, 1]; an absent confidence costs 0.25 regardless of correctness."""
    y = float(correct)
    c = missing if conf is None else conf
    return y - (c - y) ** 2
