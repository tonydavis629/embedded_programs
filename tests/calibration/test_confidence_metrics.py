import pytest

from embedded_programs.evaluation.calibration import confidence_metrics


def test_written_correctness_confidence_uses_binary_brier():
    result = confidence_metrics([1., .25], [True, False])
    assert result["acc"] == .5
    assert result["ece"] == pytest.approx(.125)
    assert result["brier"] == pytest.approx(.03125)
    assert result["selective_accuracy"][0]["acc"] == 1.
