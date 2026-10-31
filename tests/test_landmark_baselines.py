"""
Landmark baselines: cohort handling, the oracle's definition, and oracle >= Cox.
"""

import numpy as np
import pytest

from ehrsequencing.evaluation.landmark_baselines import cox_risk, oracle_risk
from ehrsequencing.evaluation.landmark_metrics import landmark_cohort, landmark_metrics
from ehrsequencing.synthetic import generate_hazard_process_sequences, scenario_config

L, H = 2, 3


@pytest.fixture(scope='module')
def split():
    seqs = generate_hazard_process_sequences(num_patients=3000, max_visits=25,
                                             config=scenario_config('early-event', seed=0))
    return seqs[:2000], seqs[2000:]


def _TE(seqs):
    return (np.array([s['outcome']['event_time'] for s in seqs]),
            np.array([s['outcome']['event_indicator'] for s in seqs]))


def test_cox_risk_defined_exactly_on_cohort(split):
    train, test = split
    risk = cox_risk(train, test, L, H)
    at_risk, _, _ = landmark_cohort(*_TE(test), L)
    assert np.isfinite(risk[at_risk]).all() and np.isnan(risk[~at_risk]).all()
    assert ((risk[at_risk] > 0) & (risk[at_risk] < 1)).all()


def test_oracle_is_product_of_true_future_hazards():
    s = {'outcome': {'event_time': 6, 'event_indicator': 0},
         'latent': {'risk_trace': {'hazard': np.array([.9, .9, .9, .1, .2, .5, .9, .9])}}}
    early = {'outcome': {'event_time': 2, 'event_indicator': 1}, 'latent': {}}
    risk = oracle_risk([s, early], L, H)
    assert risk[0] == pytest.approx(1 - 0.9 * 0.8 * 0.5)
    assert np.isnan(risk[1])


def test_oracle_beats_cox(split):
    train, test = split
    (T_tr, E_tr), (T_te, E_te) = _TE(train), _TE(test)
    cox = landmark_metrics(cox_risk(train, test, L, H), T_te, E_te, T_tr, E_tr, L, H)
    oracle = landmark_metrics(oracle_risk(test, L, H), T_te, E_te, T_tr, E_tr, L, H)
    assert oracle['auc'] > cox['auc'] + 0.05
    assert oracle['brier'] < cox['brier']
