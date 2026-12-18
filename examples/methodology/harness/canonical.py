"""
The canonical form every dataset is converted into once, so that all later code reads one format.

A prepared dataset is a folder with four files:

``events.parquet``
    One row per observation: ``subject_id`` (string), ``time`` (float, in the dataset's time unit since the
    subject's time origin, for example hours since ICU admission), ``code`` (string, what was observed) and
    ``value`` (float, NaN for an event that carries no number, such as a diagnosis code). Sorted by subject,
    then time, then code. This is the MEDS idea (subject, time, code, numeric value) with time made relative,
    which is what sequence models consume.
``subjects.parquet``
    One row per subject: ``subject_id`` and static numeric features (age, sex, unit type, ...).
``outcomes.parquet``
    One row per subject: ``subject_id``, ``end_time`` (the last time the subject is under observation, in the
    same unit as ``time``) and the dataset's outcomes (death, event times, labels).
``manifest.json``
    Where the data came from, its license, time unit, counts, and a description of every outcome column.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

EVENT_SCHEMA = pa.schema([
    ('subject_id', pa.string()),
    ('time', pa.float64()),
    ('code', pa.string()),
    ('value', pa.float64()),
])
ROW_GROUP_SIZE = 1_000_000


@dataclass
class Manifest:
    """What a prepared dataset is: provenance, units and counts."""

    name: str
    source: str
    version: str
    license: str
    time_unit: str
    time_origin: str
    description: str
    outcome_columns: Dict[str, str] = field(default_factory=dict)
    static_columns: Dict[str, str] = field(default_factory=dict)
    n_subjects: int = 0
    n_events: int = 0
    n_codes: int = 0
    created: str = ''

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


def check_events(events: pd.DataFrame) -> None:
    """Raise if the event table breaks the canonical contract."""
    missing = {'subject_id', 'time', 'code', 'value'} - set(events.columns)
    if missing:
        raise ValueError(f'events lack columns {sorted(missing)}')
    if events['time'].isna().any():
        raise ValueError('events contain missing times')
    if events['code'].isna().any():
        raise ValueError('events contain missing codes')


def write_canonical(out_dir: Path, events: pd.DataFrame, subjects: pd.DataFrame, outcomes: pd.DataFrame,
                    manifest: Manifest) -> Manifest:
    """Validate, sort and write a prepared dataset; fills the counts of ``manifest`` and returns it."""
    check_events(events)
    if 'end_time' not in outcomes.columns:
        raise ValueError('outcomes need an end_time column')
    out_dir.mkdir(parents=True, exist_ok=True)
    events = events[['subject_id', 'time', 'code', 'value']].astype(
        {'subject_id': str, 'time': 'float64', 'code': str, 'value': 'float64'})
    events = events.sort_values(['subject_id', 'time', 'code'], kind='stable').reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(events, schema=EVENT_SCHEMA, preserve_index=False),
                   out_dir / 'events.parquet', row_group_size=ROW_GROUP_SIZE)
    subjects.assign(subject_id=subjects['subject_id'].astype(str)).to_parquet(out_dir / 'subjects.parquet',
                                                                            index=False)
    outcomes.assign(subject_id=outcomes['subject_id'].astype(str)).to_parquet(out_dir / 'outcomes.parquet',
                                                                            index=False)
    manifest.n_subjects = int(subjects['subject_id'].nunique())
    manifest.n_events = int(len(events))
    manifest.n_codes = int(events['code'].nunique())
    manifest.created = datetime.now(timezone.utc).isoformat(timespec='seconds')
    (out_dir / 'manifest.json').write_text(manifest.to_json())
    return manifest


@dataclass
class CanonicalDataset:
    """A prepared dataset on disk; tables are read on demand."""

    path: Path

    @property
    def manifest(self) -> Dict:
        return json.loads((self.path / 'manifest.json').read_text())

    def events(self, columns: Optional[Sequence[str]] = None, codes: Optional[Sequence[str]] = None,
               subject_ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """The event table, optionally restricted to some columns, codes or subjects (filtered while reading)."""
        filters: List = []
        if codes is not None:
            filters.append(('code', 'in', list(codes)))
        if subject_ids is not None:
            filters.append(('subject_id', 'in', list(subject_ids)))
        return pq.read_table(self.path / 'events.parquet', columns=list(columns) if columns else None,
                             filters=filters or None).to_pandas()

    def subjects(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / 'subjects.parquet')

    def outcomes(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / 'outcomes.parquet')

    def code_counts(self) -> pd.Series:
        """How many events each code has, most frequent first."""
        codes = pq.read_table(self.path / 'events.parquet', columns=['code']).column('code')
        counts = pc.value_counts(codes).to_pylist()
        return pd.Series({c['values']: c['counts'] for c in counts}).sort_values(ascending=False)


def relative_hours(clock: pd.Series) -> np.ndarray:
    """Hours from strings ``HH:MM`` (hours may exceed 24), as used by the PhysioNet 2012 challenge."""
    parts = clock.str.split(':', n=1, expand=True)
    return parts[0].astype(float).to_numpy() + parts[1].astype(float).to_numpy() / 60.0
