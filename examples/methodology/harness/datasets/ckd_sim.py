"""
A cohort of the repository's kidney disease simulator (``ehrsequencing.synthetic.ckd``), with its truth.

What it is. Simulated adults at risk of chronic kidney disease, followed for up to about 14 years: outpatient
visits with blood pressure, creatinine and eGFR, urine albumin and HbA1c; diagnosis codes; prescriptions;
hospital stays for acute kidney injury; dialysis; deaths. Unlike any real dataset, the simulator also keeps
the truth behind the record: each patient's true kidney function every month, the true date of every move
between stages, and the true dates and causes of kidney failure and death. The methodology track uses it where
a method needs that truth (hidden stages, counterfactual outcomes). Cohorts are generated with
``scripts/data/simulate_ckd_cohort.py``; this module only converts one into the canonical form.

How it becomes canonical.

* ``subject_id`` is the simulator's patient id, for example ``ckd-0000321``.
* ``time`` is days since the patient's entry into the record (the truth table's ``entry_date``).
* Every MEDS row with a time becomes an event, except the birth row; codes keep the MEDS names, for example
  ``LAB//LOINC//98979-8`` for eGFR. A recorded death (``MEDS_DEATH``) is an event like any other, so a model
  can only see it after it happens.
* Static features are only what the record shows: age at entry, sex and race. The truth table's hidden
  quantities (baseline true eGFR, frailty, the dialysis threshold) never become inputs.
* Outcomes are the truth: true kidney failure and death times and the death cause, plus why the record ended.
* Two extra tables hold the hidden truth over time: ``truth_monthly.parquet`` (true eGFR, albuminuria, blood
  pressure and treatments each month) and ``truth_transitions.parquet`` (every true move between stages,
  dialysis and death).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from harness.canonical import Manifest, write_canonical

NAME = 'ckd_sim'
DAY = np.timedelta64(1, 'D')


def download(raw: Path, **_) -> int:
    """Simulated cohorts are generated, not downloaded."""
    raise RuntimeError('generate a cohort with scripts/data/simulate_ckd_cohort.py and pass it with --source')


def _days(times: pd.Series, origin: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(times) - pd.to_datetime(origin)) / DAY).to_numpy(float)


def prepare(raw: Path, out: Path, **_) -> Manifest:
    """Convert the cohort folder ``raw`` (with ``meds/`` and ``truth/``) into the canonical tables in ``out``."""
    ids = pd.read_parquet(raw / 'meds' / 'metadata' / 'ehrsequencing_subject_ids.parquet')
    to_patient = dict(zip(ids['subject_id'], ids['source_id']))
    truth = pd.read_parquet(raw / 'truth' / 'subjects.parquet').set_index('patient_id')
    entry = truth['entry_date']

    meds = pd.concat([pd.read_parquet(p, columns=['subject_id', 'time', 'code', 'numeric_value'])
                      for p in sorted((raw / 'meds' / 'data').glob('*.parquet'))], ignore_index=True)
    meds['subject_id'] = meds['subject_id'].map(to_patient)

    static_rows = meds[meds['time'].isna()]
    sex = static_rows[static_rows['code'].str.startswith('GENDER//')].set_index('subject_id')['code']
    race = static_rows[static_rows['code'].str.startswith('RACE//')].set_index('subject_id')['code']
    birth = meds[meds['code'] == 'MEDS_BIRTH'].set_index('subject_id')['time']
    subjects = pd.DataFrame({'subject_id': truth.index})
    subjects['age'] = ((entry.reindex(subjects['subject_id']).to_numpy()
                        - birth.reindex(subjects['subject_id']).to_numpy()) / DAY / 365.25).astype(float)
    subjects['female'] = (sex.reindex(subjects['subject_id']).to_numpy() == 'GENDER//F').astype(float)
    for name in sorted(race.dropna().unique()):
        subjects[name.replace('RACE//', 'race_')] = (race.reindex(subjects['subject_id']).to_numpy()
                                                     == name).astype(float)

    timed = meds[meds['time'].notna() & (meds['code'] != 'MEDS_BIRTH')]
    events = pd.DataFrame({'subject_id': timed['subject_id'].to_numpy(),
                           'time': _days(timed['time'], entry.reindex(timed['subject_id']).to_numpy()),
                           'code': timed['code'].to_numpy(),
                           'value': timed['numeric_value'].to_numpy(float)})

    outcomes = pd.DataFrame({
        'subject_id': truth.index,
        'end_time': _days(truth['record_end'], entry),
        'record_end_reason': truth['record_end_reason'].to_numpy(),
        'kidney_failure_time': _days(truth['dialysis_date'], entry),
        'death_time': _days(truth['death_date'], entry),
        'death_cause': truth['death_cause'].to_numpy(),
        'death_recorded': truth['death_recorded'].astype(int).to_numpy(),
    })

    out.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_parquet(raw / 'truth' / 'monthly.parquet')
    monthly.insert(1, 'time', _days(monthly['month'], entry.reindex(monthly['patient_id']).to_numpy()))
    monthly.rename(columns={'patient_id': 'subject_id'}).drop(columns='month').to_parquet(
        out / 'truth_monthly.parquet', index=False)
    transitions = pd.read_parquet(raw / 'truth' / 'transitions.parquet')
    transitions['time'] = _days(transitions['time'], entry.reindex(transitions['patient_id']).to_numpy())
    transitions.rename(columns={'patient_id': 'subject_id'}).to_parquet(out / 'truth_transitions.parquet',
                                                                        index=False)

    manifest = Manifest(
        name=out.parent.name,
        source=f'ehrsequencing.synthetic.ckd cohort at {raw}',
        version='simulator v1',
        license='synthetic (no restrictions)',
        time_unit='days',
        time_origin="the patient's entry into the record",
        description='Simulated CKD records (MEDS) with the true state behind them.',
        static_columns={'age': 'years at entry', 'female': '1 female, 0 male', 'race_*': 'one indicator per race'},
        outcome_columns={'end_time': 'day the record ends', 'record_end_reason': 'administrative, lost to '
                         'follow-up or death', 'kidney_failure_time': 'true day of dialysis start (missing if none)',
                         'death_time': 'true day of death (missing if none in follow-up)',
                         'death_cause': 'kidney, cardiovascular or other', 'death_recorded': '1 if the record shows '
                         'the death'})
    return write_canonical(out, events, subjects, outcomes, manifest)
