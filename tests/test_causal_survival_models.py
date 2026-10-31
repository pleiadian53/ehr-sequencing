"""
No look-ahead: changing anything after visit t must not change any output at visits <= t.

Each test also runs the two-way (causal=False) variant and expects a change, so the
test can tell causal from non-causal models.
"""

import pytest
import torch

from ehrsequencing.data.behrt_survival_dataset import BEHRTSurvivalDataset, collate_behrt_survival
from ehrsequencing.models.behrt import BEHRTConfig
from ehrsequencing.models.behrt_survival import BEHRTForSurvival, BEHRTSurvivalConfig
from ehrsequencing.models.hierarchical_survival import (
    HierarchicalBEHRTForSurvival,
    HierarchicalSurvivalConfig,
)

T_CUT = 2          # predictions at visits 0..T_CUT must not see visits > T_CUT
N_VISITS = 5


def _hier_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    B, V, C = 3, 6, 4
    codes = torch.randint(1, 100, (B, V, C), generator=g)
    code_mask = torch.ones(B, V, C, dtype=torch.bool)
    visit_mask = torch.zeros(B, V, dtype=torch.bool)
    visit_mask[:, :N_VISITS] = True
    codes[~visit_mask] = 0
    code_mask[~visit_mask] = False
    ages = 50 + torch.arange(V).float().expand(B, V).clone()
    time_deltas = torch.full((B, V), 30.0)
    return codes, ages, time_deltas, code_mask, visit_mask


def _perturb_after(codes, ages, time_deltas, t, seed=99):
    g = torch.Generator().manual_seed(seed)
    codes, ages, time_deltas = codes.clone(), ages.clone(), time_deltas.clone()
    codes[:, t + 1:N_VISITS] = torch.randint(1, 100, codes[:, t + 1:N_VISITS].shape, generator=g)
    ages[:, t + 1:] += 7.0
    time_deltas[:, t + 1:] += 200.0
    return codes, ages, time_deltas


@pytest.mark.parametrize('causal', [True, False])
def test_hierarchical_no_look_ahead(causal):
    torch.manual_seed(0)
    cfg = HierarchicalSurvivalConfig(vocab_size=100, hidden_dim=16, n_heads=2, n_layers_visit=2,
                                     max_visits=6, max_codes_per_visit=4, hazard_hidden_dim=8,
                                     dropout=0.0, causal=causal)
    model = HierarchicalBEHRTForSurvival(cfg).eval()
    codes, ages, deltas, code_mask, visit_mask = _hier_inputs(seed=1)
    p_codes, p_ages, p_deltas = _perturb_after(codes, ages, deltas, T_CUT)
    with torch.no_grad():
        before = model(codes, ages, deltas, code_mask, visit_mask)[:, :T_CUT + 1]
        after = model(p_codes, p_ages, p_deltas, code_mask, visit_mask)[:, :T_CUT + 1]
    assert torch.allclose(before, after, atol=1e-6) == causal


def _flat_patients(n_visits, codes_seed):
    g = torch.Generator().manual_seed(codes_seed)
    return [{'visits': [{'codes': torch.randint(1, 100, (3,), generator=g).tolist(), 'age': 50 + v}
                        for v in range(n_visits)],
             'outcome': {'event_time': n_visits - 1, 'event_indicator': 0}}
            for _ in range(3)]


@pytest.mark.parametrize('causal', [True, False])
def test_flat_no_look_ahead(causal):
    torch.manual_seed(0)
    cfg = BEHRTSurvivalConfig(
        behrt_config=BEHRTConfig(vocab_size=100, embedding_dim=16, hidden_dim=16,
                                 num_layers=2, num_heads=2, max_position=64),
        hazard_hidden_dim=8, dropout=0.0, causal=causal,
    )
    model = BEHRTForSurvival(cfg).eval()

    patients = _flat_patients(N_VISITS, codes_seed=1)
    perturbed = _flat_patients(N_VISITS, codes_seed=2)
    for p, q in zip(patients, perturbed):          # same visits 0..T_CUT, different after
        q['visits'][:T_CUT + 1] = p['visits'][:T_CUT + 1]
        for v in q['visits'][T_CUT + 1:]:
            v['age'] += 7

    def hazards(ps):
        ds = BEHRTSurvivalDataset(ps, vocab_size=100, max_seq_length=64)
        b = collate_behrt_survival([ds[i] for i in range(len(ds))])
        with torch.no_grad():
            return model(b['codes'], b['ages'], b['visit_ids'], b['attention_mask'])

    before, after = hazards(patients)[:, :T_CUT + 1], hazards(perturbed)[:, :T_CUT + 1]
    assert torch.allclose(before, after, atol=1e-6) == causal


def test_flat_causal_handles_padding_without_nan():
    torch.manual_seed(0)
    cfg = BEHRTSurvivalConfig(
        behrt_config=BEHRTConfig(vocab_size=100, embedding_dim=16, hidden_dim=16,
                                 num_layers=1, num_heads=2, max_position=64),
        hazard_hidden_dim=8, dropout=0.0,
    )
    model = BEHRTForSurvival(cfg).eval()
    ps = _flat_patients(2, codes_seed=3) + _flat_patients(6, codes_seed=4)  # ragged lengths
    ds = BEHRTSurvivalDataset(ps, vocab_size=100, max_seq_length=64)
    b = collate_behrt_survival([ds[i] for i in range(len(ds))])
    with torch.no_grad():
        h = model(b['codes'], b['ages'], b['visit_ids'], b['attention_mask'])
    assert torch.isfinite(h).all()
