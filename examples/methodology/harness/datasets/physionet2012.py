"""
PhysioNet/Computing in Cardiology Challenge 2012: predicting mortality of ICU patients.

What it is. 12,000 ICU stays (sets a, b and c, 4,000 each) from the MIMIC II database, each the first 48 hours
of the stay: up to 37 time series (vital signs, laboratory values, ventilation) sampled irregularly, six
descriptors recorded at admission, and outcomes (in-hospital death, length of stay, survival in days, SAPS-I
and SOFA scores). It is the standard benchmark for models of irregularly sampled clinical time series
(GRU-D, latent ODEs, mTAN, STraTS, neural CDEs). Source: https://physionet.org/content/challenge-2012/1.0.0/
(open access).

How it becomes canonical.

* ``subject_id`` is the ``RecordID``.
* ``time`` is hours since ICU admission (the files give ``HH:MM``, with hours past 24).
* The descriptors recorded at time 00:00 (``Age``, ``Gender``, ``Height``, ``ICUType`` and the first
  ``Weight``) become static features; -1 means not recorded and becomes missing.
* Every other row is an event; later ``Weight`` rows are events too, since weight is re-measured. ``MechVent``
  is an indicator with value 1.
* Outcomes come from ``Outcomes-<set>.txt``. ``Survival`` is days from ICU admission to death and -1 when no
  death is recorded; it becomes missing in that case.
"""

from __future__ import annotations

import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from harness.canonical import Manifest, relative_hours, write_canonical
from harness.download import RemoteFile, download_many

NAME = 'physionet_challenge_2012'
BASE_URL = 'https://physionet.org/files/challenge-2012/1.0.0/'
SETS = ('a', 'b', 'c')
DESCRIPTORS = ['RecordID', 'Age', 'Gender', 'Height', 'ICUType', 'Weight']


def download(raw: Path, workers: int = 6) -> int:
    """Fetch the three record archives and outcome files into ``raw`` and unpack the archives."""
    files = [RemoteFile(BASE_URL + f'set-{s}.tar.gz', raw / f'set-{s}.tar.gz') for s in SETS]
    files += [RemoteFile(BASE_URL + f'Outcomes-{s}.txt', raw / f'Outcomes-{s}.txt') for s in SETS]
    fetched = download_many(files, workers=workers, progress_every=0)
    for s in SETS:
        if not (raw / f'set-{s}').is_dir():
            with tarfile.open(raw / f'set-{s}.tar.gz') as archive:
                archive.extractall(raw, filter='data')
    return fetched


def _read_record(path: Path) -> Tuple[pd.DataFrame, dict]:
    table = pd.read_csv(path, dtype={'Time': str, 'Parameter': str, 'Value': float})
    table = table.dropna(subset=['Parameter'])
    hours = relative_hours(table['Time'])
    subject = path.stem
    at_admission = hours == 0.0
    static = {'subject_id': subject}
    for name in DESCRIPTORS[1:]:
        rows = table.loc[at_admission & (table['Parameter'] == name), 'Value']
        value = float(rows.iloc[0]) if len(rows) else np.nan
        static[name] = np.nan if value == -1 else value
    # The descriptor block is the first row of each descriptor at time 00:00; everything else is an event.
    descriptor_rows = table['Parameter'].isin(DESCRIPTORS) & at_admission
    first_of_kind = ~table.loc[descriptor_rows, 'Parameter'].duplicated()
    drop = descriptor_rows.copy()
    drop.loc[descriptor_rows] = first_of_kind.to_numpy()
    keep = ~drop.to_numpy() & (table['Parameter'] != 'RecordID').to_numpy()
    events = pd.DataFrame({'subject_id': subject, 'time': hours[keep],
                           'code': table['Parameter'].to_numpy()[keep],
                           'value': table['Value'].to_numpy(float)[keep]})
    events = events[~((events['code'] == 'Weight') & (events['value'] == -1))]
    return events, static


def _read_chunk(paths: List[Path]) -> Tuple[pd.DataFrame, List[dict]]:
    parts, statics = [], []
    for path in paths:
        events, static = _read_record(path)
        parts.append(events)
        statics.append(static)
    return pd.concat(parts, ignore_index=True), statics


def prepare(raw: Path, out: Path, workers: int = 8, chunk: int = 400) -> Manifest:
    """Convert the unpacked records and outcome files into the canonical tables in ``out``."""
    paths = sorted(p for s in SETS for p in (raw / f'set-{s}').glob('*.txt'))
    if not paths:
        raise FileNotFoundError(f'no records under {raw}; run the download first')
    chunks = [paths[i:i + chunk] for i in range(0, len(paths), chunk)]
    events, statics = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part, s in pool.map(_read_chunk, chunks):
            events.append(part)
            statics.extend(s)
    events = pd.concat(events, ignore_index=True)

    frames = []
    for s in SETS:
        o = pd.read_csv(raw / f'Outcomes-{s}.txt')
        frames.append(o.assign(set=s))
    o = pd.concat(frames, ignore_index=True)
    last = events.groupby('subject_id')['time'].max()
    outcomes = pd.DataFrame({
        'subject_id': o['RecordID'].astype(str),
        'set': o['set'],
        'in_hospital_death': o['In-hospital_death'].astype(int),
        'length_of_stay_days': o['Length_of_stay'].astype(float),
        'survival_days': o['Survival'].where(o['Survival'] >= 0).astype(float),
        'saps1': o['SAPS-I'].where(o['SAPS-I'] >= 0).astype(float),
        'sofa': o['SOFA'].where(o['SOFA'] >= 0).astype(float),
    })
    outcomes['end_time'] = outcomes['subject_id'].map(last).fillna(0.0).astype(float)
    manifest = Manifest(
        name=NAME,
        source=BASE_URL,
        version='1.0.0',
        license='Open Data Commons Attribution (PhysioNet open access)',
        time_unit='hours',
        time_origin='ICU admission',
        description='First 48 hours of ICU stays: irregular vital signs and laboratory values, in-hospital death.',
        static_columns={'Age': 'years', 'Gender': '0 female, 1 male', 'Height': 'cm', 'ICUType':
                        '1 coronary care, 2 cardiac surgery recovery, 3 medical, 4 surgical', 'Weight': 'kg at admission'},
        outcome_columns={'end_time': 'last hour with an event (at most 48)', 'set': 'a, b or c',
                         'in_hospital_death': '1 if the patient died in hospital',
                         'length_of_stay_days': 'days in the ICU',
                         'survival_days': 'days from ICU admission to death; missing if no death recorded',
                         'saps1': 'SAPS-I score', 'sofa': 'SOFA score'})
    return write_canonical(out, events, pd.DataFrame(statics), outcomes, manifest)
