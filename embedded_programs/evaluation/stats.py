"""Statistics helpers for paper-grade comparisons: exact binomial CIs and the
paired McNemar test for same-pool A/B system comparisons.

Single source of truth for the CI / significance numbers the cross-system aggregator and
the paper tables report. Uses scipy only.
"""
from __future__ import annotations

import random

from scipy.stats import beta, binomtest, chi2


def binomial_ci(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson (exact) two-sided CI for a binomial proportion ``k/n``.

    Exact rather than normal-approx because several pools are small and accuracies sit near
    1.0 where the normal interval misbehaves. Returns ``(low, high)`` in ``[0, 1]``."""
    if n <= 0:
        return (0.0, 1.0)
    low = 0.0 if k <= 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (low, high)


def mcnemar(a_correct, b_correct, *, exact: bool = False) -> dict:
    """Paired McNemar test on two per-record correctness vectors (aligned by record id).

    ``b`` = #(A right, B wrong); ``c`` = #(A wrong, B right) — only the discordant pairs
    carry signal. Exact binomial p when discordants are few, else the chi-square
    approximation with continuity correction. ``stat`` is the chi-square statistic."""
    a = [bool(x) for x in a_correct]
    b = [bool(x) for x in b_correct]
    if len(a) != len(b):
        raise ValueError("correctness vectors must align (same pool, same order)")
    nb = sum(1 for x, y in zip(a, b) if x and not y)
    nc = sum(1 for x, y in zip(a, b) if (not x) and y)
    nd = nb + nc
    if nd == 0:
        return {"stat": 0.0, "p": 1.0, "b": 0, "c": 0, "n": len(a)}
    if exact or nd <= 25:
        p = float(binomtest(nb, nd, 0.5).pvalue)
        stat = float((abs(nb - nc) - 1) ** 2 / nd) if nd > 1 else 0.0
    else:
        stat = float((abs(nb - nc) - 1) ** 2 / nd)
        p = float(chi2.sf(stat, 1))
    return {"stat": stat, "p": p, "b": nb, "c": nc, "n": len(a)}


def paired_bootstrap_ci(deltas, *, alpha: float = 0.05, n_boot: int = 10000,
                        seed: int = 0) -> dict:
    """Percentile bootstrap CI for the *mean* of a per-instance paired difference ``Δᵢ``.

    The soft-vs-commit study reports ``Δᵢ = err_hard(i) − err_soft(i)`` on each instance (a paired
    quantity — same read, same circuit, only the commit knob differs). Resampling instances with
    replacement and recomputing the mean gives a distribution-free CI on ``E[Δ]`` that respects the
    pairing (no normality / equal-variance assumption). The decision rule for the law: the CI
    **excludes 0** for additive ``⊕`` (soft genuinely better) and **includes 0** for extremal ``⊕``
    (the null). Returns ``mean``, ``(low, high)``, and ``excludes_zero``."""
    d = [float(x) for x in deltas]
    n = len(d)
    if n == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"),
                "excludes_zero": False, "n": 0}
    mean = sum(d) / n
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    low = boot[int((alpha / 2) * n_boot)]
    high = boot[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {"mean": mean, "low": low, "high": high, "excludes_zero": (low > 0 or high < 0), "n": n}


def cluster_bootstrap_ci(a_correct, b_correct, groups, *, alpha: float = 0.05, n_boot: int = 2000,
                         seed: int = 0) -> dict:
    """Percentile bootstrap CI for the paired accuracy difference ``acc(A) - acc(B)`` when records
    are clustered (several questions about one image): whole clusters are resampled with
    replacement, so the interval reflects the number of images, not the number of questions.
    ``groups`` gives each record's cluster id. Returns ``mean``, ``(low, high)``, ``excludes_zero``."""
    import numpy as np

    a = np.asarray(a_correct, dtype=float)
    b = np.asarray(b_correct, dtype=float)
    g = np.asarray(groups)
    if len(a) == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "excludes_zero": False,
                "n": 0, "n_groups": 0}
    ids, inverse = np.unique(g, return_inverse=True)
    G = len(ids)
    diff = np.bincount(inverse, weights=a - b, minlength=G)         # per-cluster sum of differences
    size = np.bincount(inverse, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    boot = np.sort(diff[draws].sum(1) / size[draws].sum(1))
    low = float(boot[int((alpha / 2) * n_boot)])
    high = float(boot[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])
    return {"mean": float(diff.sum() / size.sum()), "low": low, "high": high,
            "excludes_zero": bool(low > 0 or high < 0), "n": int(len(a)), "n_groups": int(G)}
