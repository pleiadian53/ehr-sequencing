"""
Multi-horizon forecast head: targets, loss weighting, horizon risk, and no look-ahead
for all three models.
"""

import math

import pytest
import torch

from ehrsequencing.data.behrt_survival_dataset import BEHRTSurvivalDataset, collate_behrt_survival
from ehrsequencing.data.hierarchical_survival_dataset import (
    HierarchicalSurvivalDataset,
    collate_hierarchical_survival,
)
from ehrsequencing.models.behrt import BEHRTConfig
from ehrsequencing.models.behrt_survival import BEHRTForSurvival, BEHRTSurvivalConfig
from ehrsequencing.models.forecast import ForecastHazardLoss, forecast_targets, horizon_risk
from ehrsequencing.models.hierarchical_survival import (
    HierarchicalBEHRTForSurvival,
    HierarchicalSurvivalConfig,
)
from ehrsequencing.models.survival_lstm import DiscreteTimeSurvivalLSTM

H = 3


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def test_targets_event():
    y, valid = forecast_targets(torch.tensor([3]), torch.tensor([1.0]), num_visits=6, horizon=3)
    # landmark t: steps target visits t+1, t+2, t+3; event at visit 3
    assert valid[0].tolist() == [[True, True, True],      # t=0 -> visits 1,2,3
                                 [True, True, False],     # t=1 -> 2,3 | 4 unknown
                                 [True, False, False],    # t=2 -> 3
                                 [False] * 3, [False] * 3, [False] * 3]   # t>=3: not at risk
    assert y[0, 0].tolist() == [0, 0, 1]
    assert y[0, 1].tolist() == [0, 1, 0]
    assert y[0, 2].tolist() == [1, 0, 0]


def test_targets_censored_at_same_visit():
    y, valid = forecast_targets(torch.tensor([3]), torch.tensor([0.0]), num_visits=6, horizon=3)
    # censored at 3 = observed event-free through visit 3: same mask, all targets 0
    assert valid[0, 2].tolist() == [True, False, False]
    assert y.sum() == 0


def test_targets_event_at_first_visit_has_no_landmark():
    _, valid = forecast_targets(torch.tensor([0]), torch.tensor([1.0]), num_visits=4, horizon=3)
    assert not valid.any()


# ---------------------------------------------------------------------------
# Loss weighting
# ---------------------------------------------------------------------------

def test_loss_weightings_by_hand():
    # Patient A: censored at 1 -> one landmark (t=0) with 1 valid step.
    # Patient B: censored at 4 -> landmarks t=0..3 with 3,3,2,1 valid steps.
    T = torch.tensor([1, 4])
    E = torch.tensor([0.0, 0.0])
    h = torch.full((2, 6, H), 0.5)                     # every valid step costs log 2
    log2 = math.log(2)
    landmark = ForecastHazardLoss('landmark')(h, T, E)
    patient = ForecastHazardLoss('patient')(h, T, E)
    # landmark: (1 + 3+3+2+1) steps over 5 landmarks
    assert landmark.item() == pytest.approx(10 * log2 / 5)
    # patient: A = 1 step / 1 landmark, B = 9 steps / 4 landmarks, averaged over patients
    assert patient.item() == pytest.approx((1 * log2 + 9 * log2 / 4) / 2)


def test_loss_without_landmarks_is_zero_and_differentiable():
    h = torch.full((1, 4, H), 0.3, requires_grad=True)
    loss = ForecastHazardLoss()(h, torch.tensor([0]), torch.tensor([1.0]))
    loss.backward()
    assert loss.item() == 0.0


def test_bad_weighting_rejected():
    with pytest.raises(ValueError):
        ForecastHazardLoss('visit')


def test_horizon_risk():
    h = torch.tensor([[[0.1, 0.2, 0.5], [0.0, 0.0, 0.0]]])   # (1, V=2, 3)
    assert horizon_risk(h, landmark=0, horizon=3).item() == pytest.approx(1 - 0.9 * 0.8 * 0.5)
    assert horizon_risk(h, landmark=0, horizon=1).item() == pytest.approx(0.1)
    with pytest.raises(ValueError):
        horizon_risk(h, landmark=0, horizon=4)


# ---------------------------------------------------------------------------
# No look-ahead, end to end, for all three models
# ---------------------------------------------------------------------------

L = 2
N_VISITS = 6


def _patients(codes_seed, n=4):
    g = torch.Generator().manual_seed(codes_seed)
    return [{'visits': [{'codes': torch.randint(1, 100, (3,), generator=g).tolist(),
                         'age': 50 + v, 'time': 30.0 * v} for v in range(N_VISITS)],
             'outcome': {'event_time': N_VISITS - 1, 'event_indicator': 1}}
            for _ in range(n)]


def _with_future_changed(patients):
    """Same visits 0..L; different codes, ages and timing afterwards; different outcome."""
    other = _patients(codes_seed=123, n=len(patients))
    for p, q in zip(patients, other):
        q['visits'][:L + 1] = [dict(v) for v in p['visits'][:L + 1]]
        for v in q['visits'][L + 1:]:
            v['age'] += 9
            v['time'] += 500.0
        q['outcome'] = {'event_time': L + 1, 'event_indicator': 0}
    return other


def _hier_batch(ps):
    ds = HierarchicalSurvivalDataset(ps, vocab_size=100, max_visits=8, max_codes_per_visit=4)
    return collate_hierarchical_survival([ds[i] for i in range(len(ds))])


def _forecast_hier(model, ps):
    b = _hier_batch(ps)
    return model.forecast(b['codes'], b['ages'], b['time_deltas'], b['code_mask'], b['visit_mask'])


def _forecast_lstm(model, ps):
    b = _hier_batch(ps)
    return model.forecast(b['codes'], b['code_mask'], b['visit_mask'])


def _forecast_flat(model, ps):
    ds = BEHRTSurvivalDataset(ps, vocab_size=100, max_seq_length=64)
    b = collate_behrt_survival([ds[i] for i in range(len(ds))])
    return model.forecast(b['codes'], b['ages'], b['visit_ids'], b['attention_mask'])


def _models():
    torch.manual_seed(0)
    hier = HierarchicalBEHRTForSurvival(HierarchicalSurvivalConfig(
        vocab_size=100, hidden_dim=16, n_heads=2, n_layers_visit=2, max_visits=8,
        max_codes_per_visit=4, hazard_hidden_dim=8, dropout=0.0, forecast_horizon=H))
    flat = BEHRTForSurvival(BEHRTSurvivalConfig(
        behrt_config=BEHRTConfig(vocab_size=100, embedding_dim=16, hidden_dim=16,
                                 num_layers=2, num_heads=2, max_position=64),
        hazard_hidden_dim=8, dropout=0.0, forecast_horizon=H))
    lstm = DiscreteTimeSurvivalLSTM(vocab_size=100, embedding_dim=16, hidden_dim=16,
                                    dropout=0.0, forecast_horizon=H)
    return {'hierarchical': (hier, _forecast_hier),
            'flat': (flat, _forecast_flat),
            'lstm': (lstm, _forecast_lstm)}


@pytest.mark.parametrize('name', ['hierarchical', 'flat', 'lstm'])
def test_forecast_at_landmark_ignores_later_visits(name):
    model, fc = _models()[name]
    model.eval()
    ps = _patients(codes_seed=1)
    with torch.no_grad():
        risk = horizon_risk(fc(model, ps), L, H)
        risk_changed = horizon_risk(fc(model, _with_future_changed(ps)), L, H)
        risk_other_past = horizon_risk(fc(model, _patients(codes_seed=2)), L, H)
    assert torch.allclose(risk, risk_changed, atol=1e-6)
    assert not torch.allclose(risk, risk_other_past, atol=1e-4)   # the past does matter


def test_forecast_requires_head():
    model = DiscreteTimeSurvivalLSTM(vocab_size=10, embedding_dim=4, hidden_dim=4)
    with pytest.raises(RuntimeError):
        model.forecast(torch.zeros(1, 2, 2, dtype=torch.long), torch.ones(1, 2, 2), torch.ones(1, 2))


def test_bidirectional_lstm_cannot_forecast():
    with pytest.raises(ValueError):
        DiscreteTimeSurvivalLSTM(vocab_size=10, bidirectional=True, forecast_horizon=3)


@pytest.mark.parametrize('name', ['hierarchical', 'flat', 'lstm'])
def test_training_reduces_loss(name):
    model, fc = _models()[name]
    ps = _patients(codes_seed=5, n=8)
    for i, p in enumerate(ps):   # mixed outcomes
        p['outcome'] = {'event_time': 1 + i % 4, 'event_indicator': i % 2}
    if name == 'flat':
        ds = BEHRTSurvivalDataset(ps, vocab_size=100, max_seq_length=64)
    else:
        ds = HierarchicalSurvivalDataset(ps, vocab_size=100, max_visits=8, max_codes_per_visit=4)
    T = torch.tensor([p['outcome']['event_time'] for p in ps])
    E = torch.tensor([float(p['outcome']['event_indicator']) for p in ps])
    loss_fn = ForecastHazardLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        loss = loss_fn(fc(model, ps), T, E)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
