"""Make ``harness`` importable and provide a small canonical dataset whose answers are known by construction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.canonical import CanonicalDataset, Manifest, write_canonical  # noqa: E402


def synthetic_tables(n_subjects: int = 40, seed: int = 0):
    """
    Subject ``s<i>`` has code ``A`` every hour from 1 to ``end`` with value ``i + time`` (slope 1), code ``B``
    (no value) at hours 2 and 5, and, for every fourth subject, a rare code ``R`` at hour 3. ``end`` is 10 for
    even subjects and 6 for odd ones. ``label`` is ``i % 2``; ``event_time`` is 7 for subjects divisible by 3
    and missing otherwise; ``other_time`` is 8 for subjects divisible by 5.
    """
    rows = []
    for i in range(n_subjects):
        end = 10 if i % 2 == 0 else 6
        for t in range(1, end + 1):
            rows.append((f's{i}', float(t), 'A', float(i + t)))
        rows += [(f's{i}', 2.0, 'B', np.nan), (f's{i}', 5.0, 'B', np.nan)]
        if i % 4 == 0:
            rows.append((f's{i}', 3.0, 'R', 1.0))
    events = pd.DataFrame(rows, columns=['subject_id', 'time', 'code', 'value'])
    ids = [f's{i}' for i in range(n_subjects)]
    subjects = pd.DataFrame({'subject_id': ids, 'age': np.arange(n_subjects, dtype=float) + 40,
                             'female': [float(i % 2) if i != 1 else np.nan for i in range(n_subjects)]})
    outcomes = pd.DataFrame({'subject_id': ids,
                             'end_time': [10.0 if i % 2 == 0 else 6.0 for i in range(n_subjects)],
                             'label': [float(i % 2) for i in range(n_subjects)],
                             'event_time': [7.0 if i % 3 == 0 else np.nan for i in range(n_subjects)],
                             'other_time': [8.0 if i % 5 == 0 else np.nan for i in range(n_subjects)]})
    return events, subjects, outcomes


@pytest.fixture
def canonical(tmp_path):
    events, subjects, outcomes = synthetic_tables()
    out = tmp_path / 'clinical' / 'toy' / 'canonical'
    manifest = Manifest(name='toy', source='test', version='0', license='none', time_unit='hours',
                        time_origin='start', description='synthetic')
    write_canonical(out, events, subjects, outcomes, manifest)
    return CanonicalDataset(out), tmp_path
