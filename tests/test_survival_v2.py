"""
Sanity tests for the v2 hazard-process synthetic survival generator.

These tests verify that the generator produces data with the structural
properties claimed in the design doc
(``dev/planning/discrete_time_survival_analysis/synthetic_generator_v2.md``):

* Schema conformance — output dicts have all required keys.
* Event rate in target band — the original v2.0 calibration (~50–65 %).
* **Signal exists**: per-visit hazard rises monotonically across quintiles of
  the observable linear predictor (top/bottom ≥ 2×).
* **Time-varying Cox PH** recovers the linear-predictor coefficients with
  the correct sign and p < 0.05 — i.e. the features that drive the hazard
  process are statistically detectable as such.
* **Non-informative censoring**: a time-varying Cox PH fitted to the
  *censoring* hazard finds no dependence on the covariates (v2.1: per-visit
  dropout plus a common administrative end on the visit scale).
* **Recency matters** — the acute-disease coefficient (recency-weighted)
  has a larger magnitude than chronic (cumulative).
* **Intervention reduces hazard** — treatment coefficient is negative.

The tests use ``lifelines`` for Cox PH fitting and concordance computation;
``ehrsequencing`` ships it as a dev dependency.

To run:
    pytest tests/test_survival_v2.py -v
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

# lifelines emits a lot of harmless warnings; silence them at module load
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from lifelines import CoxTimeVaryingFitter  # noqa: E402

from ehrsequencing.synthetic import (  # noqa: E402
    DATA_PRESETS,
    HazardProcessConfig,
    STAGE_THRESHOLDS,
    generate_hazard_process_sequences,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def local_sequences() -> list[dict]:
    """2k patients at the ``local`` scale — used by every signal-detection test."""
    return generate_hazard_process_sequences(
        **DATA_PRESETS["local"], config=HazardProcessConfig(seed=42),
    )


@pytest.fixture(scope="module")
def time_varying_panel(local_sequences) -> pd.DataFrame:
    """(start, stop, event, x_t) panel for time-varying Cox PH."""
    rows: list[dict] = []
    for pid, s in enumerate(local_sequences):
        if not s["visits"]:
            continue
        T = s["outcome"]["event_time"]
        E = s["outcome"]["event_indicator"]
        feats = s["risk_trace"]["features"]
        for t in range(min(T + 1, len(feats))):
            rows.append(dict(
                id=pid, start=t, stop=t + 1,
                event=int(E and t == T),
                chronic=float(feats[t, 0]), acute=float(feats[t, 1]),
                comorbid=float(feats[t, 2]), treat=float(feats[t, 3]),
                age=float(feats[t, 4]),
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
class TestSchema:
    def test_smoke_runs(self):
        seqs = generate_hazard_process_sequences(
            **DATA_PRESETS["smoke"], config=HazardProcessConfig(seed=0),
        )
        assert len(seqs) == DATA_PRESETS["smoke"]["num_patients"]

    def test_output_dict_keys(self, local_sequences):
        required = {"visits", "outcome", "state_traces", "risk_trace", "phenotype_label"}
        for s in local_sequences[:50]:
            assert required.issubset(s.keys()), f"missing keys: {required - s.keys()}"

    def test_outcome_format(self, local_sequences):
        for s in local_sequences:
            if not s["visits"]:
                continue
            assert "event_time" in s["outcome"]
            assert "event_indicator" in s["outcome"]
            assert s["outcome"]["event_indicator"] in (0, 1)
            assert 0 <= s["outcome"]["event_time"] < len(s["visits"])

    def test_state_traces_present(self, local_sequences):
        for s in local_sequences[:50]:
            traces = s["state_traces"]
            for disease in STAGE_THRESHOLDS:
                assert disease in traces, f"state trace missing for {disease}"
                if s["visits"]:
                    assert len(traces[disease]) == len(s["visits"])

    def test_state_trace_values_in_range(self, local_sequences):
        for s in local_sequences:
            for disease, thresholds in STAGE_THRESHOLDS.items():
                trace = s["state_traces"].get(disease, [])
                for stage in trace:
                    assert 0 <= stage <= len(thresholds), (
                        f"{disease} stage {stage} out of range "
                        f"[0, {len(thresholds)}]"
                    )

    def test_risk_trace_shape(self, local_sequences):
        for s in local_sequences[:50]:
            if not s["visits"]:
                continue
            rt = s["risk_trace"]
            n_visits = len(s["visits"])
            assert rt["features"].shape == (n_visits, 5)
            assert rt["hazard"].shape == (n_visits,)
            assert rt["logit"].shape == (n_visits,)
            assert np.all((rt["hazard"] >= 0) & (rt["hazard"] <= 1))


# ---------------------------------------------------------------------------
# Marginal statistics
# ---------------------------------------------------------------------------
class TestMarginalStatistics:
    def test_v20_event_rate_in_band(self):
        """The original (v2.0) calibration targeted a ~50–65 % event rate. Under v2.1
        the same hazard settings give ~74 %, because low-burden patients are no longer
        censored early; scenario targets for v2.1 are checked per scenario."""
        seqs = generate_hazard_process_sequences(
            **DATA_PRESETS["local"], config=HazardProcessConfig(seed=42, version="2.0"),
        )
        er = np.mean([s["outcome"]["event_indicator"] for s in seqs])
        assert 0.45 < er < 0.70, f"event rate {er:.2%} outside [0.45, 0.70]"

    def test_event_time_distribution(self, local_sequences):
        """Events should not all happen at visit 0 or all at the last visit."""
        ets = np.array([
            s["outcome"]["event_time"] for s in local_sequences
            if s["outcome"]["event_indicator"] == 1
        ])
        assert ets.std() > 1.0, "event times have collapsed to a single value"
        assert np.percentile(ets, 5) >= 0
        # Median event time should be in the early-to-middle range
        assert 1 <= np.median(ets) <= 15


# ---------------------------------------------------------------------------
# Signal-detection tests — the core claim of v2 is "signal exists & is learnable"
# ---------------------------------------------------------------------------
def _hazard_by_observable_risk(seqs: list[dict], config: HazardProcessConfig) -> list[float]:
    """Observed per-visit hazard (events / at-risk visits) by quintile of the
    observable linear predictor β·x_t (the generator's η without the unobservable
    frailty), over each patient's observed at-risk visits.

    Chronic burden on its own is *not* a marginal risk marker here: the per-visit
    hazard is flat or falling across burden 0 / 1 / 2+ (v2.1: 0.10 / 0.12 / 0.09)
    because treatment, which lowers the hazard, accumulates with burden. The 2026-05
    stratified "ever had an event" tests passed only because low-burden patients
    were censored earlier (fixed in v2.1)."""
    beta = np.array([config.beta_chronic, config.beta_acute, config.beta_comorbid,
                     -config.beta_treat, config.beta_age])
    eta, event = [], []
    for s in seqs:
        T, E = s["outcome"]["event_time"], s["outcome"]["event_indicator"]
        eta.extend(s["risk_trace"]["features"][: T + 1] @ beta)
        event.extend(int(E == 1 and t == T) for t in range(T + 1))
    eta, event = np.array(eta), np.array(event)
    bins = np.digitize(eta, np.quantile(eta, [0.2, 0.4, 0.6, 0.8]))
    return [event[bins == k].mean() for k in range(5)]


class TestSignalExists:
    def test_hazard_increases_with_observable_risk(self, local_sequences):
        h = _hazard_by_observable_risk(local_sequences, HazardProcessConfig(seed=42))
        assert all(a < b for a, b in zip(h, h[1:])), f"hazard not increasing: {np.round(h, 3)}"

    def test_observable_risk_hazard_ratio(self, local_sequences):
        """Top-quintile per-visit hazard should be ≥ 2× the bottom quintile."""
        h = _hazard_by_observable_risk(local_sequences, HazardProcessConfig(seed=42))
        assert h[-1] / h[0] >= 2.0, f"top/bottom hazard ratio {h[-1] / h[0]:.2f}× < 2×"


# ---------------------------------------------------------------------------
# Time-varying Cox PH — recovers the linear predictor
# ---------------------------------------------------------------------------
class TestTimeVaryingCoxPH:
    @pytest.fixture(scope="class")
    def fitted_model(self, time_varying_panel) -> CoxTimeVaryingFitter:
        ctv = CoxTimeVaryingFitter(penalizer=0.01)
        ctv.fit(
            time_varying_panel,
            id_col="id", event_col="event",
            start_col="start", stop_col="stop",
        )
        return ctv

    def test_chronic_coef_positive_and_significant(self, fitted_model):
        summary = fitted_model.summary.loc["chronic"]
        assert summary["coef"] > 0, f"chronic coef should be positive, got {summary['coef']}"
        assert summary["p"] < 0.05, f"chronic p={summary['p']} not significant"

    def test_acute_coef_positive_and_significant(self, fitted_model):
        summary = fitted_model.summary.loc["acute"]
        assert summary["coef"] > 0
        assert summary["p"] < 0.05

    def test_treatment_coef_negative_and_significant(self, fitted_model):
        """Intervention should reduce hazard — coef must be negative."""
        summary = fitted_model.summary.loc["treat"]
        assert summary["coef"] < 0, f"treatment coef should be negative, got {summary['coef']}"
        assert summary["p"] < 0.05

    def test_acute_dominates_chronic(self, fitted_model):
        """Recency-weighted acute feature should have higher exp(coef) than the
        cumulative chronic feature — the recency design choice should be
        statistically visible."""
        chronic_hr = fitted_model.summary.loc["chronic", "exp(coef)"]
        acute_hr = fitted_model.summary.loc["acute", "exp(coef)"]
        assert acute_hr > chronic_hr, (
            f"recency design failed: chronic HR={chronic_hr:.2f}, "
            f"acute HR={acute_hr:.2f}"
        )


# ---------------------------------------------------------------------------
# Non-informative censoring — the censoring hazard ignores the covariates
# ---------------------------------------------------------------------------
class TestCensoringIndependentOfCovariates:
    """Replaces the 2026-05 permutation-null test, which fitted Cox to features at
    the end of the record. Once the record ends at the event/censoring time, those
    features encode follow-up length, so that test measured the label, not
    censoring. It also missed that v2.0 censoring depends strongly on covariates
    (chronic coef -0.78, p < 1e-4), because records ended when the
    disease-generated trajectory ran out."""

    @pytest.fixture(scope="class")
    def censoring_model(self, local_sequences) -> CoxTimeVaryingFitter:
        rows = []
        for pid, s in enumerate(local_sequences):
            T, E = s["outcome"]["event_time"], s["outcome"]["event_indicator"]
            feats = s["risk_trace"]["features"]
            for t in range(T + 1):
                rows.append(dict(id=pid, start=t, stop=t + 1, censored=int(E == 0 and t == T),
                                 chronic=float(feats[t, 0]), treat=float(feats[t, 3]),
                                 age=float(feats[t, 4])))
        return CoxTimeVaryingFitter(penalizer=0.01).fit(
            pd.DataFrame(rows), id_col="id", event_col="censored",
            start_col="start", stop_col="stop",
        )

    @pytest.mark.parametrize("covariate", ["chronic", "treat", "age"])
    def test_censoring_hazard_ignores_covariate(self, censoring_model, covariate):
        row = censoring_model.summary.loc[covariate]
        assert abs(row["coef"]) < 0.15 and row["p"] > 0.01, (
            f"censoring depends on {covariate}: coef={row['coef']:.3f}, p={row['p']:.4f}"
        )
