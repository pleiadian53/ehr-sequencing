"""Kidney disease simulator: the equations it relies on, the truth it keeps, and the record it writes."""

import numpy as np
import pandas as pd
import pytest

from ehrsequencing.clinical.kidney import creatinine_from_egfr, egfr_ckd_epi_2021, kfre_risk
from ehrsequencing.data import MEDSAdapter
from ehrsequencing.synthetic.ckd import CKDSimulatorConfig, parametric_baseline, simulate_ckd_cohort
from ehrsequencing.synthetic.ckd.population import cohort_mask, nhanes_baseline


def run(n=1500, seed=3, **treatment):
    cfg = CKDSimulatorConfig(seed=seed)
    for key, value in treatment.items():
        setattr(cfg.treatment, key, value)
    return simulate_ckd_cohort(cfg, baseline=parametric_baseline(n, np.random.default_rng(11)))


@pytest.fixture(scope='module')
def cohort():
    return run()


def test_creatinine_inverts_the_egfr_equation():
    egfr = np.array([5, 14, 30, 59, 75, 90, 120, 140.0])
    for female in (False, True):
        for age in (25, 55, 85):
            scr = creatinine_from_egfr(egfr, np.full(len(egfr), age), np.full(len(egfr), female))
            assert np.allclose(egfr_ckd_epi_2021(scr, age, female), egfr, rtol=1e-10)


def test_kfre_matches_the_published_formula_and_orders_risk():
    # Man, 70, eGFR 30, ACR 300 mg/g, by hand from the coefficients and centring values.
    lp = (-0.2201 * (7.0 - 7.036) + 0.2467 * (1 - 0.5642) - 0.5567 * (6.0 - 7.222) + 0.4510 * (np.log(300) - 5.137))
    assert kfre_risk(70, False, 30, 300, years=5) == pytest.approx(1 - 0.9240 ** np.exp(lp))
    assert kfre_risk(70, False, 30, 300, years=2) == pytest.approx(1 - 0.9750 ** np.exp(lp))
    assert kfre_risk(70, False, 20, 300) > kfre_risk(70, False, 40, 300)
    assert kfre_risk(70, False, 30, 1000) > kfre_risk(70, False, 30, 30)
    assert kfre_risk(70, False, 30, 300, region='non_north_america') < kfre_risk(70, False, 30, 300)
    with pytest.raises(ValueError):
        kfre_risk(70, False, 30, 300, years=3)


def test_same_seed_gives_the_same_cohort(cohort):
    again = run()
    pd.testing.assert_frame_equal(cohort.events, again.events)
    pd.testing.assert_frame_equal(cohort.monthly, again.monthly)


def test_a_policy_change_leaves_untouched_patients_identical(cohort):
    """Common random numbers: a patient never given an SGLT2 inhibitor under usual care lives the same life
    when the drug is withheld from everyone."""
    never = run(sglt2_policy='never')
    treated = set(cohort.monthly.loc[cohort.monthly['on_sglt2'], 'patient_id'])
    untouched = cohort.monthly[~cohort.monthly['patient_id'].isin(treated)].reset_index(drop=True)
    same = never.monthly[~never.monthly['patient_id'].isin(treated)].reset_index(drop=True)
    assert len(treated) > 0
    pd.testing.assert_frame_equal(untouched, same)


def test_treatment_slows_decline_and_delays_dialysis():
    always, never = run(n=3000, sglt2_policy='always'), run(n=3000, sglt2_policy='never')
    assert always.monthly['on_sglt2'].any() and not never.monthly['on_sglt2'].any()
    assert always.subjects['dialysis_date'].notna().sum() < never.subjects['dialysis_date'].notna().sum()
    ratio = (always.monthly.groupby('patient_id')['decline_per_year'].mean()
             / never.monthly.groupby('patient_id')['decline_per_year'].mean()).median()
    assert 0.5 < ratio < 0.75


def test_record_stops_at_the_end_of_the_record(cohort):
    end = cohort.subjects.set_index('patient_id')['record_end']
    events = cohort.events
    last = events.groupby('patient_id')['timestamp'].max()
    # Hospital stays that begin before the end may run a few days past it; nothing else may.
    assert (last <= end[last.index] + pd.Timedelta(days=40)).all()
    outpatient = events[events['code'] == 'OUTPATIENT']
    assert (outpatient['timestamp'].to_numpy() <= end[outpatient['patient_id']].to_numpy()).all()
    assert events.groupby('patient_id')['timestamp'].apply(lambda t: t.is_monotonic_increasing).all()


def test_truth_tables_agree_with_each_other(cohort):
    s = cohort.subjects.set_index('patient_id')
    deaths = cohort.transitions[cohort.transitions['to_state'] == 'death'].set_index('patient_id')['time']
    assert set(deaths.index) == set(s.index[s['death_date'].notna()])
    assert (deaths == s.loc[deaths.index, 'death_date']).all()
    starts = cohort.transitions[cohort.transitions['to_state'] == 'dialysis'].set_index('patient_id')['time']
    assert (starts == s.loc[starts.index, 'dialysis_date']).all()
    last_month = cohort.monthly.groupby('patient_id')['month'].max()
    died = s['death_date'].dropna()
    assert (last_month[died.index] <= died).all()
    # A recorded death is a true death that happened while the record was open.
    recorded = cohort.patients.set_index('patient_id')['death_date'].dropna()
    assert (recorded == s.loc[recorded.index, 'death_date']).all()
    assert (s.loc[recorded.index, 'record_end_reason'] == 'death').all()


def test_ckd_codes_follow_laboratory_evidence(cohort):
    events = cohort.events
    stage_codes = {'N18.1', 'N18.2', 'N18.31', 'N18.32', 'N18.4', 'N18.5'}
    first_code = events[events['code'].isin(stage_codes)].groupby('patient_id')['timestamp'].min()
    labs = events[events['code'].isin(['98979-8', '9318-7'])]
    abnormal = labs[((labs['code'] == '98979-8') & (labs['value'].astype(float) < 60))
                    | ((labs['code'] == '9318-7') & (labs['value'].astype(float) >= 30))]
    span = abnormal.groupby('patient_id')['timestamp'].agg(['min', 'max'])
    assert len(first_code) > 0
    for pid, when in first_code.items():
        assert pid in span.index
        assert span.loc[pid, 'min'] <= when - pd.Timedelta(days=90)


def test_record_reads_back_through_meds(cohort, tmp_path):
    root = cohort.to_meds(str(tmp_path / 'meds'))
    meds = MEDSAdapter(str(root))
    patients = meds.load_patients()
    events = meds.load_events()
    assert len(patients) == len(cohort.patients)
    assert len(events) == len(cohort.events)
    first = events[0]
    row = cohort.events.iloc[0]
    assert (first.patient_id, first.timestamp, first.code, first.code_type) == \
        (row['patient_id'], row['timestamp'], row['code'], row['code_type'])


def test_truth_is_saved(cohort, tmp_path):
    root = cohort.save_truth(str(tmp_path / 'truth'))
    assert pd.read_parquet(root / 'transitions.parquet').shape == cohort.transitions.shape
    assert (root / 'config.json').exists()


def test_nhanes_baseline_follows_weights_cohort_and_shrinks_albumin():
    rng = np.random.default_rng(0)
    n = 4000
    participants = pd.DataFrame({
        'SEQN': np.arange(n), 'cycle': 2017, 'age': rng.uniform(20, 85, n), 'female': rng.random(n) < 0.5,
        'race_ethnicity': 3.0, 'WTMEC2YR': np.where(np.arange(n) % 2 == 0, 3.0, 1.0), 'WTMEC4YR': np.nan,
        'diabetes': rng.random(n) < 0.2, 'hba1c': 5.6, 'sbp': rng.normal(125, 15, n),
        'egfr': rng.normal(90, 20, n).clip(10), 'uacr': np.exp(rng.normal(2, 1.2, n)), 'in_sample': True,
    })
    base = nhanes_baseline(20_000, np.random.default_rng(1), 'adults', participants)
    assert base['age'].between(40, 81).all()
    seqn = base['source_id'].str.split('-').str[1].astype(int)
    assert (seqn % 2 == 0).mean() == pytest.approx(0.75, abs=0.02)        # drawn in proportion to weight
    eligible = participants[cohort_mask(participants, 'adults')]
    assert np.log(base['uacr']).std() < np.log(eligible['uacr']).std()
    ckd = nhanes_baseline(500, np.random.default_rng(2), 'ckd_g3_g4', participants)
    assert (ckd['egfr'] < 75).all()
