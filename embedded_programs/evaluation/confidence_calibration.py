"""Development-only calibration of confidence in a fixed returned answer."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def fit_calibrator(rows, *, split, ridge=1e-4):
    """Fit one monotone logistic map from development correctness, not answer tokens.

    The two parameters and ridge strength are shared across methods. This transforms
    reported confidence only; it does not alter any program, readout or prediction.
    Invalid calls have fixed correctness probability zero and stay in every metric.
    """
    if split not in ('validation', 'calibration'):
        raise ValueError('confidence calibration requires development outcomes')
    modes = {r['readout'] for r in rows}
    if len(modes) != 1:
        raise ValueError('fit each fixed readout separately')
    valid = [r for r in rows if r['pred'] is not None]
    result = {'kind': 'monotone logistic correctness calibration', 'fit_split': split,
        'fit_readout': next(iter(modes)), 'fit_ids': sorted({r['id'] for r in rows}),
        'fit_groups': sorted({r['group'] for r in rows}), 'n': len(rows), 'n_valid': len(valid),
        'ridge': ridge, 'epsilon': 1e-6, 'slope': 1., 'intercept': 0.,
        'status': 'no_valid_outputs' if not valid else 'pending'}
    if not valid:
        return result
    x = logit(np.clip([r['conf'] for r in valid], result['epsilon'], 1 - result['epsilon']))
    y = np.array([r['correct'] for r in valid], dtype=float)

    def objective(parameters):
        slope, intercept = parameters
        z = slope * x + intercept
        error = expit(z) - y
        loss = np.mean(np.logaddexp(0, z) - y * z) + ridge * ((slope - 1) ** 2 + intercept ** 2)
        gradient = [np.mean(error * x) + 2 * ridge * (slope - 1), np.mean(error) + 2 * ridge * intercept]
        return loss, np.array(gradient)

    fit = minimize(objective, [1., 0.], jac=True, bounds=[(0., None), (None, None)], method='L-BFGS-B')
    if not fit.success:
        raise ValueError(f'calibration fit failed: {fit.message}')
    result.update(slope=float(fit.x[0]), intercept=float(fit.x[1]), status='fitted',
                  penalized_development_nll=float(fit.fun))
    return result


def apply_calibrator(rows, fitted):
    """Apply frozen parameters without consulting held-out correctness; preserve answers."""
    if {r['id'] for r in rows} & set(fitted['fit_ids']) or {r['group'] for r in rows} & set(fitted['fit_groups']):
        raise ValueError('calibration fit and held-out groups overlap')
    if any(r['readout'] != fitted['fit_readout'] for r in rows):
        raise ValueError('calibrator belongs to a different readout')
    raw = np.array([r['conf'] for r in rows])
    confidence = expit(fitted['slope'] * logit(np.clip(raw, fitted['epsilon'], 1 - fitted['epsilon']))
                       + fitted['intercept'])
    return [{**r, 'raw_conf': r['conf'], 'conf': float(c) if r['pred'] is not None else 0.,
             'confidence_kind': 'development_fitted_correctness_probability'} for r, c in zip(rows, confidence)]
