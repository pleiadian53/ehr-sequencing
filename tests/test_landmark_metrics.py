"""
Adapter conventions for the scikit-survival landmark metrics.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ehrsequencing.evaluation.landmark_metrics import landmark_cohort, landmark_metrics

L, H = 2, 3


def _no_early_censoring(seed, n=400):
    """Outcomes where nobody in the landmark cohort is censored before visit L+H."""
    rng = np.random.default_rng(seed)
    T = rng.integers(L + 1, L + 9, n)                       # all at risk after L
    E = np.where(T <= L + H, 1, rng.integers(0, 2, n))      # censoring only at >= L+H+1
    return T, E


def test_cohort_and_residual_times():
    T = np.array([1, 2, 3, 5, 5])
    E = np.array([1, 0, 1, 1, 0])
    at_risk, residual, event = landmark_cohort(T, E, landmark=2)
    assert at_risk.tolist() == [False, False, True, True, True]
    assert residual.tolist() == [1.0, 3.0, 3.5]           # censored at 5 -> observed through 5
    assert event.tolist() == [True, True, False]


def test_matches_plain_auc_and_brier_without_early_censoring():
    T_tr, E_tr = _no_early_censoring(0)
    T_te, E_te = _no_early_censoring(1)
    rng = np.random.default_rng(2)
    y = (E_te == 1) & (T_te <= L + H)                       # event within the window
    risk = np.clip(0.3 * y + rng.uniform(0, 0.7, len(y)), 0, 1)
    m = landmark_metrics(risk, T_te, E_te, T_tr, E_tr, L, H)
    assert m['auc'] == pytest.approx(roc_auc_score(y, risk), abs=1e-9)
    assert m['brier'] == pytest.approx(np.mean((y - risk) ** 2), abs=1e-9)
    assert m['n_censored_in_window'] == 0
    assert m['n_events_in_window'] == y.sum()


def test_censored_exactly_at_horizon_is_a_control():
    T_tr, E_tr = _no_early_censoring(0)
    T_te, E_te = _no_early_censoring(1)
    T_te = np.append(T_te, L + H)                           # censored at visit L+H ...
    E_te = np.append(E_te, 0)
    y = (E_te == 1) & (T_te <= L + H)
    risk = np.where(y, 0.6, 0.4)
    risk[-1] = 0.9                                          # ... and given the highest risk
    m = landmark_metrics(risk, T_te, E_te, T_tr, E_tr, L, H)
    assert m['auc'] == pytest.approx(roc_auc_score(y, risk), abs=1e-9)   # label 0 = control
    assert m['auc'] < 1.0


def test_patients_outside_cohort_are_ignored():
    T_tr, E_tr = _no_early_censoring(0)
    T_te, E_te = _no_early_censoring(1)
    y = (E_te == 1) & (T_te <= L + H)
    risk = np.where(y, 0.7, 0.2)
    base = landmark_metrics(risk, T_te, E_te, T_tr, E_tr, L, H)
    T2 = np.concatenate([T_te, [0, 1, 2]])                  # not at risk after L
    E2 = np.concatenate([E_te, [1, 0, 1]])
    r2 = np.concatenate([risk, [np.nan, np.nan, np.nan]])
    m = landmark_metrics(r2, T2, E2, T_tr, E_tr, L, H)
    assert m['auc'] == base['auc'] and m['n_at_risk'] == base['n_at_risk']


def test_nan_risk_inside_cohort_rejected():
    T, E = _no_early_censoring(0)
    risk = np.full(len(T), 0.5)
    risk[0] = np.nan
    with pytest.raises(ValueError):
        landmark_metrics(risk, T, E, T, E, L, H)


def test_km_null_has_zero_skill():
    rng = np.random.default_rng(3)
    T = rng.integers(0, 15, 600)
    E = rng.integers(0, 2, 600)                              # includes early censoring
    at_risk, res, ev = landmark_cohort(T, E, L)
    from lifelines import KaplanMeierFitter
    null = 1 - KaplanMeierFitter().fit(res, ev).survival_function_at_times(H).iloc[0]
    m = landmark_metrics(np.full(len(T), null), T, E, T, E, L, H)
    assert m['brier_skill'] == pytest.approx(0.0, abs=1e-12)


def test_calibration_bins_without_early_censoring():
    """With no censoring before the horizon, each bin's KM observed risk must equal the
    raw fraction with an event in the window, and track the true probabilities."""
    rng = np.random.default_rng(4)
    n = 6000
    p = rng.uniform(0.05, 0.6, n)                           # true P(event in window)
    in_window = rng.random(n) < p
    T = np.where(in_window, rng.integers(L + 1, L + H + 1, n), rng.integers(L + H + 1, L + 12, n))
    E = np.where(in_window, 1, rng.integers(0, 2, n))
    m = landmark_metrics(p, T, E, T, E, L, H)
    assert len(m['calibration']) == 10

    edges = np.quantile(p, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, 9)
    for k, b in enumerate(m['calibration']):
        assert b['observed'] == pytest.approx(in_window[bins == k].mean(), abs=1e-12)
        assert b['n'] == (bins == k).sum()
    pred = [b['mean_predicted'] for b in m['calibration']]
    obs = [b['observed'] for b in m['calibration']]
    assert np.corrcoef(pred, obs)[0, 1] > 0.95
