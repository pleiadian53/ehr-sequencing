"""
Shared metrics, so every method is scored the same way. Inputs are NumPy arrays; masks select the entries of
padded targets that exist.

Forecasts of a value
    ``mae``, ``rmse``: error of a point forecast. ``crps_gaussian``, ``crps_samples``, ``crps_quantiles``: the
    continuous ranked probability score of a forecast distribution, in the unit of the value; lower is better,
    and for a point forecast it reduces to the absolute error. ``pinball_loss`` for one quantile.
    ``interval_coverage`` and ``interval_width``: how often a central interval holds the observed value, and how
    wide it is; an 80% interval should cover about 80%.
Risks of an event
    ``auroc``, ``average_precision`` for a yes/no outcome; ``concordance_index`` (Harrell's C) for a time to
    event with censoring, where a higher risk score should go with an earlier event.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import norm

INV_SQRT_PI = 1.0 / np.sqrt(np.pi)


def _select(y: np.ndarray, *arrays: np.ndarray, mask: Optional[np.ndarray] = None):
    if mask is None:
        mask = np.isfinite(y)
    mask = np.asarray(mask, dtype=bool)
    return (np.asarray(y)[mask],) + tuple(np.asarray(a)[mask] for a in arrays)


# ---------------------------------------------------------------------------------------- point forecasts
def mae(y: np.ndarray, prediction: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    y, p = _select(y, prediction, mask=mask)
    return float(np.mean(np.abs(p - y)))


def rmse(y: np.ndarray, prediction: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    y, p = _select(y, prediction, mask=mask)
    return float(np.sqrt(np.mean((p - y) ** 2)))


# ---------------------------------------------------------------------------------------- distributions
def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Mean CRPS of normal forecasts N(mu, sigma^2), in closed form:
    sigma * (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)) with z = (y - mu) / sigma.
    """
    y, mu, sigma = _select(y, mu, sigma, mask=mask)
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    return float(np.mean(sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - INV_SQRT_PI)))


def crps_samples(y: np.ndarray, samples: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Mean CRPS of forecasts given as samples, ``samples`` of shape (n, m), by the energy form
    E|X - y| - E|X - X'| / 2, where the second term uses the sorted samples in O(m log m):
    E|X - X'| = (2 / m^2) * sum_i (2 i - m - 1) x_(i) for i = 1..m.
    """
    y = np.asarray(y, dtype=float)
    samples = np.asarray(samples, dtype=float)
    if mask is None:
        mask = np.isfinite(y)
    y, samples = y[mask], samples[mask]
    m = samples.shape[1]
    first = np.mean(np.abs(samples - y[:, None]), axis=1)
    ordered = np.sort(samples, axis=1)
    weights = (2 * np.arange(1, m + 1) - m - 1) / m ** 2
    second = 2 * ordered @ weights
    return float(np.mean(first - 0.5 * second))


def pinball_loss(y: np.ndarray, quantile: np.ndarray, level: float, mask: Optional[np.ndarray] = None) -> float:
    """Mean pinball (quantile) loss of the ``level`` quantile forecast."""
    y, q = _select(y, quantile, mask=mask)
    diff = y - q
    return float(np.mean(np.maximum(level * diff, (level - 1) * diff)))


def crps_quantiles(y: np.ndarray, quantiles: np.ndarray, levels: Sequence[float],
                   mask: Optional[np.ndarray] = None) -> float:
    """
    CRPS approximated from quantile forecasts, ``quantiles`` of shape (n, K) at ``levels``: twice the mean
    pinball loss over evenly spaced levels (exact as the levels become dense).
    """
    quantiles = np.asarray(quantiles)
    return float(2 * np.mean([pinball_loss(y, quantiles[:, k], level, mask) for k, level in enumerate(levels)]))


def interval_coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                      mask: Optional[np.ndarray] = None) -> float:
    y, lo, hi = _select(y, lower, upper, mask=mask)
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_width(lower: np.ndarray, upper: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    lower, upper = np.asarray(lower), np.asarray(upper)
    if mask is not None:
        lower, upper = lower[mask], upper[mask]
    return float(np.mean(upper - lower))


def gaussian_forecast_report(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, mask: Optional[np.ndarray] = None,
                             levels: Sequence[float] = (0.5, 0.8, 0.95)) -> Dict[str, float]:
    """MAE, RMSE, CRPS, and coverage and width of central intervals, for normal forecasts."""
    out = {'mae': mae(y, mu, mask), 'rmse': rmse(y, mu, mask), 'crps': crps_gaussian(y, mu, sigma, mask)}
    for level in levels:
        half = norm.ppf(0.5 + level / 2) * np.asarray(sigma)
        out[f'coverage_{int(level * 100)}'] = interval_coverage(y, mu - half, mu + half, mask)
        out[f'width_{int(level * 100)}'] = interval_width(mu - half, mu + half, mask)
    return out


# ---------------------------------------------------------------------------------------- events
def auroc(label: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(label, score))


def average_precision(label: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(label, score))


def concordance_index(duration: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """
    Harrell's C for a time to event: among comparable pairs, the share where the subject with the higher risk
    had the earlier event. ``event`` is 1 for an observed event (for one cause of a competing-risks task, pass
    ``event == k``). Uses lifelines' O(n log n) implementation, which expects a score that is high for long
    survival, so the risk is negated.
    """
    from lifelines.utils import concordance_index as lifelines_c
    return float(lifelines_c(np.asarray(duration), -np.asarray(risk), np.asarray(event)))
