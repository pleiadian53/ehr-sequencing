"""
v2.1 observation model: chronological visits, record ends at event/dropout,
complete history only under 'latent', and v2.0 still reproducible.
"""

import hashlib
import json

import numpy as np
import pytest

from ehrsequencing.synthetic import (
    DATA_PRESETS,
    HazardProcessConfig,
    generate_hazard_process_sequences,
    scenario_config,
)

N, MAX_V, MAX_C = 300, 50, 30


@pytest.fixture(scope='module')
def seqs():
    return generate_hazard_process_sequences(num_patients=N, vocab_size=1000, max_visits=MAX_V,
                                             max_codes_per_visit=MAX_C,
                                             config=HazardProcessConfig(seed=3))


class TestObservationBoundary:

    def test_record_ends_at_event_or_dropout(self, seqs):
        for s in seqs:
            assert len(s['visits']) == s['outcome']['event_time'] + 1

    def test_observed_record_is_prefix_of_latent(self, seqs):
        for s in seqs:
            n = len(s['visits'])
            assert s['latent']['visits'][:n] == s['visits']

    def test_latent_history_continues_past_boundary_for_some(self, seqs):
        # otherwise the boundary test above would be vacuous
        assert any(len(s['latent']['visits']) > len(s['visits']) for s in seqs)

    def test_traces_cut_at_boundary(self, seqs):
        for s in seqs:
            n = len(s['visits'])
            assert all(len(tr) == n for tr in s['state_traces'].values())
            assert all(len(v) == n for v in s['risk_trace'].values())


class TestChronology:

    def test_time_strictly_increasing_from_zero(self, seqs):
        for s in seqs:
            times = [v['time'] for v in s['latent']['visits']]
            assert times[0] == 0.0
            assert all(b > a for a, b in zip(times, times[1:]))

    def test_age_follows_time(self, seqs):
        for s in seqs:
            vs = s['latent']['visits']
            for a, b in zip(vs, vs[1:]):
                # time in days (30 per month), age in years
                assert b['age'] - a['age'] == pytest.approx((b['time'] - a['time']) / 360.0)

    def test_multimorbid_visits_exist(self, seqs):
        from ehrsequencing.synthetic.survival_v2 import _CODE_TO_DISEASE
        diseases = [{_CODE_TO_DISEASE[c][0] for c in v['codes'] if c in _CODE_TO_DISEASE}
                    for s in seqs for v in s['latent']['visits']]
        disease_visits = [d for d in diseases if d]
        assert np.mean([len(d) > 1 for d in disease_visits]) > 0.05


class TestCapsAndValidation:

    def test_caps(self, seqs):
        for s in seqs:
            assert len(s['latent']['visits']) == MAX_V   # common administrative end
            assert all(1 <= len(v['codes']) <= MAX_C for v in s['latent']['visits'])
            assert all(len(set(v['codes'])) == len(v['codes']) for v in s['latent']['visits'])

    def test_codes_fit_vocab(self, seqs):
        assert max(c for s in seqs for v in s['visits'] for c in v['codes']) < 1000

    def test_small_vocab_rejected(self):
        with pytest.raises(ValueError, match='vocab_size'):
            generate_hazard_process_sequences(num_patients=5, vocab_size=500)

    def test_smoke_preset_vocab_fits(self):
        generate_hazard_process_sequences(**DATA_PRESETS['smoke'], config=HazardProcessConfig(seed=0))

    def test_unknown_version_rejected(self):
        with pytest.raises(ValueError, match='version'):
            generate_hazard_process_sequences(num_patients=5,
                                              config=HazardProcessConfig(version='3'))


class TestReproducibility:

    def test_patient_independent_of_cohort_size(self):
        cfg = HazardProcessConfig(seed=11)
        small = generate_hazard_process_sequences(num_patients=20, config=cfg)
        large = generate_hazard_process_sequences(num_patients=60, config=cfg)
        for a, b in zip(small, large):
            assert a['visits'] == b['visits'] and a['outcome'] == b['outcome']

    @pytest.mark.parametrize('seed,digest', [
        (0, '649ba4c5788faa901bc712f64657966b112a19b240f23449cfa6834a9dcb98c4'),
        (7, 'f6ff12c0e54a073dd7ac1d461c3d38fea784fbc30e3bc851f7ce30fe558369f3'),
    ])
    def test_v20_reproduces_original_output(self, seed, digest):
        # Digests recorded from the pre-v2.1 generator (commit 9f53737) on 2026-10-30.
        seqs = generate_hazard_process_sequences(
            num_patients=150, vocab_size=1000, max_visits=50, max_codes_per_visit=30,
            config=HazardProcessConfig(seed=seed, version='2.0'))
        blob = json.dumps([[s['visits'], s['outcome'], s['state_traces'],
                            np.round(s['risk_trace']['hazard'], 6).tolist()] for s in seqs],
                          sort_keys=True)
        assert hashlib.sha256(blob.encode()).hexdigest() == digest


def test_scenario_config():
    cfg = scenario_config('early-event', seed=5)
    assert cfg.seed == 5 and cfg.alpha == HazardProcessConfig().alpha
    with pytest.raises(KeyError):
        scenario_config('no-such-scenario')
