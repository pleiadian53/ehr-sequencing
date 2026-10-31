"""
Label handling under truncation for the survival dataset adapters.

If truncation removes the event visit, the patient must be censored at the last
visible visit (event_indicator = 0), never left as an earlier event.
"""

import pytest

from ehrsequencing.data.behrt_survival_dataset import BEHRTSurvivalDataset
from ehrsequencing.data.hierarchical_survival_dataset import HierarchicalSurvivalDataset
from ehrsequencing.data.survival_labels import censor_outside_window


def _patient(n_visits, codes_per_visit, event_time, event_indicator):
    visits = [
        {'codes': list(range(1 + 10 * v, 1 + 10 * v + codes_per_visit)),
         'age': 50 + v, 'time': 30 * v}
        for v in range(n_visits)
    ]
    return {'visits': visits,
            'outcome': {'event_time': event_time, 'event_indicator': event_indicator}}


def _labels(item):
    return int(item['event_time']), float(item['event_indicator'])


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('event_time,indicator,last,expected', [
    (5, 1.0, 2, (2, 0.0)),   # event cut off -> censored at last visible
    (5, 0.0, 2, (2, 0.0)),   # censoring cut off -> censored at last visible
    (2, 1.0, 2, (2, 1.0)),   # event at last visible visit is kept
    (1, 1.0, 2, (1, 1.0)),   # event inside window is kept
])
def test_censor_outside_window(event_time, indicator, last, expected):
    assert censor_outside_window(event_time, indicator, last) == expected


# ---------------------------------------------------------------------------
# Flat BEHRT dataset
# ---------------------------------------------------------------------------

class TestFlatTruncationLabels:
    # 4 visits x 4 codes = 16 tokens; max_seq_length=6 keeps visit 0 and half of visit 1.
    MAX_SEQ = 6

    def _item(self, event_time, event_indicator):
        ds = BEHRTSurvivalDataset([_patient(4, 4, event_time, event_indicator)],
                                  vocab_size=100, max_seq_length=self.MAX_SEQ)
        return ds[0]

    def test_truncation_happens(self):
        item = self._item(3, 1)
        assert item['attention_mask'].sum() == self.MAX_SEQ
        assert item['visit_ids'][:self.MAX_SEQ].tolist() == [0, 0, 0, 0, 1, 1]
        assert int(item['num_visits']) == 2

    def test_event_after_window_becomes_censored(self):
        assert _labels(self._item(3, 1)) == (1, 0.0)

    def test_censoring_after_window_moves_to_last_visible(self):
        assert _labels(self._item(2, 0)) == (1, 0.0)

    def test_event_in_partially_visible_visit_is_kept(self):
        assert _labels(self._item(1, 1)) == (1, 1.0)

    def test_event_inside_window_is_kept(self):
        assert _labels(self._item(0, 1)) == (0, 1.0)

    def test_no_truncation_keeps_labels(self):
        ds = BEHRTSurvivalDataset([_patient(4, 4, 3, 1)], vocab_size=100, max_seq_length=64)
        item = ds[0]
        assert _labels(item) == (3, 1.0)
        assert int(item['num_visits']) == 4


# ---------------------------------------------------------------------------
# Hierarchical dataset
# ---------------------------------------------------------------------------

class TestHierarchicalTruncationLabels:
    MAX_VISITS = 3

    def _item(self, event_time, event_indicator, codes_per_visit=4, max_codes=30):
        ds = HierarchicalSurvivalDataset([_patient(6, codes_per_visit, event_time, event_indicator)],
                                         vocab_size=100, max_visits=self.MAX_VISITS,
                                         max_codes_per_visit=max_codes)
        return ds[0]

    def test_truncation_happens(self):
        item = self._item(5, 1)
        assert int(item['visit_mask'].sum()) == self.MAX_VISITS
        assert int(item['num_visits']) == self.MAX_VISITS

    def test_event_after_window_becomes_censored(self):
        assert _labels(self._item(5, 1)) == (2, 0.0)

    def test_censoring_after_window_moves_to_last_visible(self):
        assert _labels(self._item(4, 0)) == (2, 0.0)

    def test_event_at_last_visible_visit_is_kept(self):
        assert _labels(self._item(2, 1)) == (2, 1.0)

    def test_code_truncation_within_visit_keeps_labels(self):
        item = HierarchicalSurvivalDataset([_patient(3, 8, 2, 1)], vocab_size=100,
                                           max_visits=10, max_codes_per_visit=3)[0]
        assert int(item['code_mask'].sum()) == 9
        assert _labels(item) == (2, 1.0)


# ---------------------------------------------------------------------------
# Flat BEHRT risk score (A1): visit mask and batch invariance
# ---------------------------------------------------------------------------

class TestFlatRiskScore:

    @pytest.fixture
    def model(self):
        import torch
        from ehrsequencing.models.behrt import BEHRTConfig
        from ehrsequencing.models.behrt_survival import BEHRTForSurvival, BEHRTSurvivalConfig

        torch.manual_seed(0)
        cfg = BEHRTSurvivalConfig(
            behrt_config=BEHRTConfig(vocab_size=100, embedding_dim=16, hidden_dim=16,
                                     num_layers=1, num_heads=2, max_position=64),
            hazard_hidden_dim=8, dropout=0.0,
        )
        return BEHRTForSurvival(cfg).eval()

    @staticmethod
    def _batch(patients):
        from ehrsequencing.data.behrt_survival_dataset import collate_behrt_survival
        ds = BEHRTSurvivalDataset(patients, vocab_size=100, max_seq_length=64)
        return collate_behrt_survival([ds[i] for i in range(len(ds))])

    def _risk(self, model, patients):
        import torch
        b = self._batch(patients)
        with torch.no_grad():
            hazards = model(b['codes'], b['ages'], b['visit_ids'], b['attention_mask'])
        mask = model.visit_mask_from_tokens(b['visit_ids'], b['attention_mask'], hazards.shape[1])
        return model.compute_risk_score(hazards, visit_mask=mask), mask

    def test_visit_mask_matches_aggregation(self, model):
        import torch
        b = self._batch([_patient(2, 3, 1, 1), _patient(5, 2, 4, 0)])
        emb = torch.randn(*b['codes'].shape, 4)
        _, agg_mask = model.aggregate_visits(emb, b['visit_ids'], b['attention_mask'])
        mask = model.visit_mask_from_tokens(b['visit_ids'], b['attention_mask'], agg_mask.shape[1])
        assert torch.equal(mask, agg_mask)
        assert mask.sum(dim=1).tolist() == [2.0, 5.0]

    def test_risk_score_independent_of_batch_mates(self, model):
        import torch
        short = _patient(2, 3, 1, 1)
        alone, _ = self._risk(model, [short])
        with_long, _ = self._risk(model, [short, _patient(8, 3, 7, 0)])
        assert torch.allclose(alone[0], with_long[0], atol=1e-6)
