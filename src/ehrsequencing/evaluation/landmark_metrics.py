"""
Landmark forecast metrics: Q(L, H) = "event-free and observed after visit L, using
visits 0..L, what is P(event at one of visits L+1..L+H)?"

scikit-survival is the reference implementation (IPCW cumulative/dynamic AUC and
Brier score). This module only adapts our discrete-time data to it:

1. Landmark cohort: patients with T > L (event-free and still observed after visit L).
   Times become residual visit counts R = T - L.
2. Discrete-time convention: a patient censored at visit C was observed event-free
   *through* C, so censoring times are passed as C + 0.5. A patient censored exactly
   at the horizon is then a control (scikit-survival requires T_j > t for controls),
   and censoring never ties with an event time.
3. The censoring distribution for IPCW is estimated (Kaplan–Meier, no covariates)
   from the *training* landmark cohort. This assumes censoring does not depend on
   covariates, which tests/test_survival_v2.py checks for the v2.1 generator.

Calibration uses deciles of predicted risk, with observed risk per decile from a
Kaplan–Meier estimate (censoring-aware), not the raw event fraction.
"""

from __future__ import annotations

import numpy as np
from lifelines import KaplanMeierFitter
from sksurv.metrics import brier_score, cumulative_dynamic_auc
from sksurv.util import Surv

CENSOR_OFFSET = 0.5


def landmark_cohort(event_times, event_indicators, landmark: int):
    """
    Args:
        event_times:      (N,) event/censoring visit index T
        event_indicators: (N,) 1 if event, 0 if censored
        landmark:         prediction visit L

    Returns:
        at_risk:  (N,) bool, T > L
        residual: (n_at_risk,) float, T - L (+0.5 if censored)
        event:    (n_at_risk,) bool
    """
    T = np.asarray(event_times, dtype=float)
    E = np.asarray(event_indicators).astype(bool)
    at_risk = T > landmark
    residual = T[at_risk] - landmark + np.where(E[at_risk], 0.0, CENSOR_OFFSET)
    return at_risk, residual, E[at_risk]


def _km_risk(residual: np.ndarray, event: np.ndarray, horizon: int) -> float:
    km = KaplanMeierFitter().fit(residual, event)
    return float(1.0 - km.survival_function_at_times(horizon).iloc[0])


def landmark_metrics(
    risk_test,
    event_times_test,
    event_indicators_test,
    event_times_train,
    event_indicators_train,
    landmark: int,
    horizon: int,
    n_bins: int = 10,
) -> dict:
    """
    Metrics for Q(landmark, horizon).

    Args:
        risk_test:   (N_test,) predicted P(event in visits L+1..L+H | visits <= L).
                     Entries for patients outside the landmark cohort are ignored.
        event_times_test, event_indicators_test:   (N_test,) outcomes
        event_times_train, event_indicators_train: (N_train,) outcomes, used only to
                     estimate the censoring distribution and the KM null model
        landmark:    L
        horizon:     H
        n_bins:      calibration bins (quantiles of predicted risk)

    Returns:
        dict with
            auc          IPCW cumulative/dynamic AUC at L+H
            brier        IPCW Brier score at L+H
            brier_null   Brier score of the KM null (same risk for everyone)
            brier_skill  1 - brier / brier_null
            n_at_risk, n_events_in_window, n_censored_in_window
            calibration  list of {mean_predicted, observed, n} per bin
    """
    at_risk_te, res_te, ev_te = landmark_cohort(event_times_test, event_indicators_test, landmark)
    _, res_tr, ev_tr = landmark_cohort(event_times_train, event_indicators_train, landmark)
    risk = np.asarray(risk_test, dtype=float)[at_risk_te]
    if not np.isfinite(risk).all():
        raise ValueError("risk must be finite for every patient in the landmark cohort")

    y_train = Surv.from_arrays(event=ev_tr, time=res_tr)
    y_test = Surv.from_arrays(event=ev_te, time=res_te)
    times = np.array([float(horizon)])

    auc, _ = cumulative_dynamic_auc(y_train, y_test, risk, times)
    _, brier = brier_score(y_train, y_test, (1.0 - risk)[:, None], times)
    null_risk = _km_risk(res_tr, ev_tr, horizon)
    _, brier_null = brier_score(y_train, y_test, np.full((len(risk), 1), 1.0 - null_risk), times)

    calibration = []
    edges = np.unique(np.quantile(risk, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, risk, side='right') - 1, 0, len(edges) - 2)
    for b in range(len(edges) - 1):
        sel = bins == b
        if sel.sum() == 0:
            continue
        calibration.append({
            'mean_predicted': float(risk[sel].mean()),
            'observed':       _km_risk(res_te[sel], ev_te[sel], horizon),
            'n':              int(sel.sum()),
        })

    return {
        'auc':                  float(auc[0]),
        'brier':                float(brier[0]),
        'brier_null':           float(brier_null[0]),
        'brier_skill':          float(1.0 - brier[0] / brier_null[0]),
        'n_at_risk':            int(at_risk_te.sum()),
        'n_events_in_window':   int((ev_te & (res_te <= horizon)).sum()),
        'n_censored_in_window': int((~ev_te & (res_te <= horizon)).sum()),
        'calibration':          calibration,
    }
