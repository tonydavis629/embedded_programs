"""The written-confidence reward is a proper score for correctness."""
import pytest

from embedded_programs.training.rlcr import parse_confidence, rlcr_reward


@pytest.mark.parametrize("correct,conf,expected", [
    (True, 1, 1), (True, 0, 0), (False, 0, 0), (False, 1, -1),
    (True, None, 0.75), (False, None, -0.25),
])
def test_reward_table(correct, conf, expected):
    assert rlcr_reward(correct, conf) == expected


@pytest.mark.parametrize("p", [0, .13, .5, .91, 1])
def test_expected_reward_maximized_at_truth(p):
    scores = [p * rlcr_reward(True, i / 100) + (1 - p) * rlcr_reward(False, i / 100)
              for i in range(101)]
    assert scores.index(max(scores)) / 100 == p


@pytest.mark.parametrize("text,expected", [
    ("Confidence: 0.3\nAnswer: 2\nConfidence: .81", .81),
    ("  Confidence: 1.2  ", 1), ("Confidence: 0", 0),
    ("Confidence: high", None), ("My Confidence: 0.8", None),
    ("Confidence: 0.7 maybe", None), ("Answer: 9", None),
])
def test_parse_only_complete_confidence_lines(text, expected):
    assert parse_confidence(text) == expected
