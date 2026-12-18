"""
PhysioNet/Computing in Cardiology Challenge 2019: early prediction of sepsis from ICU data.

What it is. 40,336 ICU stays from two US hospital systems (training sets A and B), one row per hour of the stay,
with 8 vital signs, 26 laboratory values and 6 demographic fields; missing values are kept as published.
License: Creative Commons Attribution 4.0. Source: https://physionet.org/content/challenge-2019/1.0.0/
(DOI 10.13026/v64v-d857), read from PhysioNet's open-data mirror on Amazon S3.

How it becomes canonical.

* ``subject_id`` is ``<set>_<file stem>``, for example ``A_p000001``.
* ``time`` is ``ICULOS``, the hour of the ICU stay (1 for the first hour), so the time unit is hours since ICU
  admission.
* Every non-missing vital sign or laboratory value becomes one event whose code is the column name.
* Static features: ``Age``, ``Gender`` (1 male, 0 female, as published), ``Unit1`` and ``Unit2`` (medical or
  surgical ICU, often missing) and ``HospAdmTime`` (hours between hospital and ICU admission, negative).
* Outcomes. The published ``SepsisLabel`` is shifted: for a patient who develops sepsis at hour
  :math:`t_{\\mathrm{sepsis}}`, the label is 1 from hour :math:`t_{\\mathrm{sepsis}} - 6` onward, so that a
  model is rewarded for predicting six hours ahead. The onset is therefore recovered as the first labeled hour
  plus 6. A patient labeled from the first hour may have been septic on arrival; ``first_label_hour`` keeps the
  published value so such cases can be excluded.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from harness.canonical import Manifest, write_canonical
from harness.download import s3_mirror

NAME = 'physionet_challenge_2019'
BUCKET = 'physionet-open'
PREFIX = 'challenge-2019/1.0.0/training/'
SETS = ('training_setA', 'training_setB')
MEASUREMENTS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2', 'BaseExcess', 'HCO3', 'FiO2', 'pH',
                'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine',
                'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium',
                'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets']
STATIC = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime']
LABEL_LEAD_HOURS = 6


def download(raw: Path, workers: int = 32) -> int:
    """Mirror both training sets into ``raw/training_setA`` and ``raw/training_setB``; returns files fetched."""
    return s3_mirror(BUCKET, PREFIX, raw, strip_prefix=PREFIX, workers=workers)


def _read_stay(path: Path) -> Tuple[pd.DataFrame, dict, dict]:
    hospital = 'A' if path.parent.name.endswith('A') else 'B'
    subject = f'{hospital}_{path.stem}'
    table = pd.read_csv(path, sep='|')
    long = table[['ICULOS'] + MEASUREMENTS].melt(id_vars='ICULOS', var_name='code', value_name='value')
    long = long.dropna(subset=['value'])
    events = pd.DataFrame({'subject_id': subject, 'time': long['ICULOS'].to_numpy(float),
                           'code': long['code'].to_numpy(), 'value': long['value'].to_numpy(float)})
    first = table.iloc[0]
    static = {'subject_id': subject, **{c: float(first[c]) for c in STATIC}}
    positive = table.loc[table['SepsisLabel'] == 1, 'ICULOS']
    first_label = float(positive.iloc[0]) if len(positive) else np.nan
    outcome = {'subject_id': subject, 'hospital': hospital, 'end_time': float(table['ICULOS'].max()),
               'sepsis': int(len(positive) > 0), 'first_label_hour': first_label,
               'sepsis_onset_hour': first_label + LABEL_LEAD_HOURS if len(positive) else np.nan}
    return events, static, outcome


def _read_chunk(paths: List[Path]) -> Tuple[pd.DataFrame, List[dict], List[dict]]:
    parts, statics, outcomes = [], [], []
    for path in paths:
        events, static, outcome = _read_stay(path)
        parts.append(events)
        statics.append(static)
        outcomes.append(outcome)
    return pd.concat(parts, ignore_index=True), statics, outcomes


def prepare(raw: Path, out: Path, workers: int = 8, chunk: int = 500) -> Manifest:
    """Convert the mirrored ``.psv`` files into the canonical tables in ``out``."""
    paths = sorted(p for s in SETS for p in (raw / s).glob('*.psv'))
    if not paths:
        raise FileNotFoundError(f'no .psv files under {raw}; run the download first')
    chunks = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
    events, statics, outcomes = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part, s, o in pool.map(_read_chunk, chunks):
            events.append(part)
            statics.extend(s)
            outcomes.extend(o)
    manifest = Manifest(
        name=NAME,
        source='https://physionet.org/content/challenge-2019/1.0.0/ (mirror s3://physionet-open)',
        version='1.0.0',
        license='CC BY 4.0',
        time_unit='hours',
        time_origin='ICU admission (time 1 = first hour of the stay)',
        description='Hourly vital signs and laboratory values of ICU stays, with sepsis onset (Sepsis-3).',
        static_columns={'Age': 'years', 'Gender': '1 male, 0 female', 'Unit1': 'medical ICU (1/0, often missing)',
                        'Unit2': 'surgical ICU (1/0, often missing)',
                        'HospAdmTime': 'hours from hospital admission to ICU admission'},
        outcome_columns={'end_time': 'last hour of the stay in the data',
                         'hospital': 'A or B (training set, one per hospital system)',
                         'sepsis': '1 if the stay has any positive SepsisLabel',
                         'first_label_hour': 'first hour with SepsisLabel = 1 (onset minus 6)',
                         'sepsis_onset_hour': 'estimated sepsis onset: first labeled hour plus 6'})
    return write_canonical(out, pd.concat(events, ignore_index=True), pd.DataFrame(statics),
                           pd.DataFrame(outcomes), manifest)
