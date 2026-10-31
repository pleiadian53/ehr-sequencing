"""
Non-neural baselines for the landmark question Q(L, H), on the same cohorts and
outcomes as the neural models (see landmark_metrics.py).

- cox_risk:    Cox PH fitted on the training landmark cohort, using the generator's
               hand-crafted features at visit L (chronic burden, acute exposure,
               comorbid pairs, treatment, age). These are computed from observed
               codes up to L, but they are the generator's own feature definitions:
               a "right features, linear model" reference, not a naive baseline.
- oracle_risk: 1 - prod(1 - true hazard) over visits L+1..L+H from the simulator's
               latent history. It knows future covariates and frailty, so it is an
               upper bound, never an achievable target.

The Kaplan–Meier null (same risk for everyone) is reported by landmark_metrics as
``brier_null``; its AUC is 0.5 by construction.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError

from .landmark_metrics import landmark_cohort

FEATURE_NAMES = ('chronic', 'acute', 'comorbid', 'treat', 'age')


def _features_at(seqs: list[dict], landmark: int) -> np.ndarray:
    """(N, 5) generator features at visit L; NaN rows for patients without visit L."""
    out = np.full((len(seqs), len(FEATURE_NAMES)), np.nan)
    for i, s in enumerate(seqs):
        feats = s['risk_trace']['features']        # observed window only
        if feats.shape[0] > landmark:
            out[i] = feats[landmark]
    return out


def _outcomes(seqs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    T = np.array([s['outcome']['event_time'] for s in seqs])
    E = np.array([s['outcome']['event_indicator'] for s in seqs])
    return T, E


def cox_risk(train_seqs: list[dict], test_seqs: list[dict], landmark: int, horizon: int,
             penalizer: float = 0.01) -> np.ndarray:
    """
    (N_test,) P(event in visits L+1..L+H) from a landmark Cox model; NaN outside the cohort.

    Features that are constant in the training cohort are dropped. If the fit still
    fails (tiny cohorts), the Kaplan–Meier risk is used for everyone and a
    ``RuntimeWarning`` is raised so callers can record the fallback.
    """
    T_tr, E_tr = _outcomes(train_seqs)
    at_risk, residual, event = landmark_cohort(T_tr, E_tr, landmark)
    df = pd.DataFrame(_features_at(train_seqs, landmark)[at_risk], columns=FEATURE_NAMES)
    cols = [c for c in FEATURE_NAMES if df[c].nunique() > 1]
    df['R'], df['E'] = residual, event.astype(int)

    T_te, E_te = _outcomes(test_seqs)
    at_risk_te, _, _ = landmark_cohort(T_te, E_te, landmark)
    X = pd.DataFrame(_features_at(test_seqs, landmark)[at_risk_te], columns=FEATURE_NAMES)
    risk = np.full(len(test_seqs), np.nan)
    try:
        cph = CoxPHFitter(penalizer=penalizer).fit(df[cols + ['R', 'E']], duration_col='R',
                                                   event_col='E')
        surv = cph.predict_survival_function(X[cols], times=[float(horizon)]).values[0]
        risk[at_risk_te] = 1.0 - surv
    except (ConvergenceError, ValueError) as e:
        warnings.warn(f"landmark Cox Q({landmark},{horizon}) failed ({e.__class__.__name__}); "
                      f"using the Kaplan-Meier risk for everyone", RuntimeWarning)
        km = KaplanMeierFitter().fit(residual, event)
        risk[at_risk_te] = 1.0 - km.survival_function_at_times(float(horizon)).iloc[0]
    return risk


def oracle_risk(test_seqs: list[dict], landmark: int, horizon: int) -> np.ndarray:
    """(N_test,) 1 - prod(1 - true hazard) over visits L+1..L+H (latent history)."""
    risk = np.full(len(test_seqs), np.nan)
    for i, s in enumerate(test_seqs):
        if s['outcome']['event_time'] <= landmark:
            continue
        full = s.get('latent', s)          # v2.0 records expose the full trajectory directly
        hazard = full['risk_trace']['hazard'][landmark + 1: landmark + 1 + horizon]
        risk[i] = 1.0 - np.prod(1.0 - hazard)
    return risk
