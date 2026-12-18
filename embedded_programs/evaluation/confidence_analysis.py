"""Confidence uncertainty from frozen outcomes; no answer keys or model execution."""
import numpy as np


def paired_confidence_intervals(confidence, correct, groups, *, modes=('soft', 'commit'), n_boot, seed, n_bins=10, alpha=.05):
    """Whole-group bootstrap of mean per-seed ECE/Brier and their paired differences.

    Arrays are [fitted seed, one of two modes, question]. ECE is nonlinear: take
    absolute bin residuals within each seed, then average, never pool fitted seeds.
    Group bin sums are sufficient statistics, so repeated questions stay together
    without materializing a resampled question tensor for each of 10,000 draws.
    """
    confidence, correct = np.asarray(confidence), np.asarray(correct)
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups, n = int(inverse.max()) + 1, len(groups)
    sizes = np.bincount(inverse, minlength=n_groups)
    residuals = np.zeros((*confidence.shape[:2], n_groups, n_bins))
    squares = np.zeros((*confidence.shape[:2], n_groups))
    for s in range(len(confidence)):
        for m in range(2):
            error = confidence[s, m] - correct[s, m]
            bins = np.clip((confidence[s, m] * n_bins).astype(int), 0, n_bins - 1)
            residuals[s, m] = np.bincount(inverse * n_bins + bins, weights=error,
                minlength=n_groups * n_bins).reshape(n_groups, n_bins)
            squares[s, m] = np.bincount(inverse, weights=error ** 2, minlength=n_groups)
    estimates = {'ece': np.abs(residuals.sum(2)).sum(-1).mean(0) / n,
                 'brier': squares.sum(-1).mean(0) / n}
    boot = {key: np.empty((n_boot, 2)) for key in estimates}
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, 128):
        batch = min(128, n_boot - start)
        draws = rng.integers(0, n_groups, size=(batch, n_groups))
        weights = np.zeros((batch, n_groups))
        np.add.at(weights, (np.arange(batch)[:, None], draws), 1)
        denominator = weights @ sizes
        sums = np.einsum('bg,smgk->bsmk', weights, residuals, optimize=True)
        boot['ece'][start:start + batch] = np.abs(sums).sum(-1).mean(1) / denominator[:, None]
        sums = np.einsum('bg,smg->bsm', weights, squares, optimize=True)
        boot['brier'][start:start + batch] = sums.mean(1) / denominator[:, None]

    def interval(estimate, samples):
        ordered = np.sort(samples)
        low = float(ordered[int(alpha / 2 * n_boot)])
        high = float(ordered[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])
        return {'mean': float(estimate), 'low': low, 'high': high, 'n': n, 'n_groups': n_groups,
                'excludes_zero': bool(low > 0 or high < 0)}

    left, right = modes
    return {key: {left: interval(value[0], boot[key][:, 0]),
                  right: interval(value[1], boot[key][:, 1]),
                  left + '_minus_' + right: interval(value[0] - value[1], boot[key][:, 0] - boot[key][:, 1])}
            for key, value in estimates.items()}
