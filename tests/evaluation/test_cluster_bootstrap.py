"""Scene-level bootstrap: questions about one image are not independent, so the CI on a paired
accuracy difference must resample scenes, not questions."""
import random

from embedded_programs.evaluation.stats import cluster_bootstrap_ci, paired_bootstrap_ci


def _paired_data(n_scenes=60, per_scene=6, seed=0):
    """Per-scene outcomes duplicated across that scene's questions: perfectly clustered data."""
    rng = random.Random(seed)
    a, b, groups = [], [], []
    for scene in range(n_scenes):
        a_ok, b_ok = rng.random() < 0.7, rng.random() < 0.6
        for _ in range(per_scene):
            a.append(a_ok)
            b.append(b_ok)
            groups.append(scene)
    return a, b, groups


def test_cluster_ci_is_wider_than_the_question_level_ci_and_covers_the_difference():
    a, b, groups = _paired_data()
    truth = sum(a) / len(a) - sum(b) / len(b)
    cluster = cluster_bootstrap_ci(a, b, groups, n_boot=2000, seed=0)
    flat = paired_bootstrap_ci([float(x) - float(y) for x, y in zip(a, b)], n_boot=2000, seed=0)
    assert abs(cluster["mean"] - truth) < 1e-9
    assert cluster["low"] <= truth <= cluster["high"]
    assert cluster["high"] - cluster["low"] > flat["high"] - flat["low"]
    assert cluster["n_groups"] == 60 and cluster["n"] == 360


def test_cluster_ci_is_deterministic_and_flags_a_clear_difference():
    a, b, groups = _paired_data(seed=1)
    first, second = (cluster_bootstrap_ci(a, b, groups, n_boot=500, seed=3) for _ in range(2))
    assert first == second
    strong = cluster_bootstrap_ci([True] * 200, [i % 4 == 0 for i in range(200)], [i // 5 for i in range(200)])
    assert strong["excludes_zero"] and strong["low"] > 0
