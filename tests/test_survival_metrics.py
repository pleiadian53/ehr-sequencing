"""
The shared C-index must agree with lifelines, including tie handling.
"""

import numpy as np
import pytest
import torch
from lifelines.utils import concordance_index as lifelines_ci

from ehrsequencing.evaluation import concordance_index


def _lifelines(risk, time, event):
    # lifelines ranks by predicted survival: higher score = longer survival
    return lifelines_ci(time, -np.asarray(risk, dtype=float), event)


@pytest.mark.parametrize('seed', range(5))
def test_matches_lifelines_with_discrete_times_and_ties(seed):
    rng = np.random.default_rng(seed)
    n = 300
    time = rng.integers(0, 12, n)                      # visit-index times: many ties
    event = rng.random(n) < 0.6
    risk = np.round(rng.normal(size=n) - 0.1 * time, 1)  # rounded: many risk ties
    assert concordance_index(risk, time, event) == pytest.approx(
        _lifelines(risk, time, event), abs=1e-12)


def test_accepts_torch_tensors():
    risk = torch.tensor([0.9, 0.5, 0.1])
    time = torch.tensor([1, 2, 3])
    event = torch.tensor([1.0, 1.0, 0.0])
    assert concordance_index(risk, time, event) == 1.0


def test_risk_tie_counts_half():
    assert concordance_index([0.3, 0.3], [1, 3], [1, 0]) == 0.5


def test_event_vs_censored_at_same_time_is_comparable():
    # censored at the same time counts as surviving longer
    assert concordance_index([0.9, 0.1], [2, 2], [1, 0]) == 1.0
    assert concordance_index([0.1, 0.9], [2, 2], [1, 0]) == 0.0


def test_two_events_at_same_time_not_comparable():
    # only the (0, 2) and (1, 2) pairs count; both concordant
    assert concordance_index([0.1, 0.9, 0.0], [2, 2, 5], [1, 1, 0]) == 1.0


def test_no_comparable_pairs_returns_half():
    assert concordance_index([0.2, 0.8], [1, 2], [0, 0]) == 0.5


def test_reversed_ranking_is_zero():
    assert concordance_index([0.1, 0.5, 0.9], [1, 2, 3], [1, 1, 1]) == 0.0
