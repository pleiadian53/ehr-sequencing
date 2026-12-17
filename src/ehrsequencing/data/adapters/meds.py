"""
Read and write the Medical Event Data Standard (MEDS).

MEDS stores a whole dataset as one long table of events, one row per measurement: who (``subject_id``),
when (``time``), what (``code``), and an optional number or text. It is the format the published EHR
foundation models and benchmarks read: ETHOS builds its patient timelines from it, MEDS-Tab and the MEDS-DEV
tasks are defined on it, and ready-made converters exist for MIMIC-IV, eICU, OMOP and FHIR. An adapter that
reads MEDS therefore lets this package run on any of those sources, and a writer that turns Synthea output
into MEDS lets the same code path run on synthetic data today and on MIMIC-IV once access is granted.

The layout, as specified by MEDS 0.4::

    <root>/data/**/*.parquet                  events; all rows of a subject in one file, contiguous, by time
    <root>/metadata/dataset.json              dataset name, the ETL that wrote it, MEDS version
    <root>/metadata/codes.parquet             one row per code: code, description, parent_codes
    <root>/metadata/subject_splits.parquet    subject_id, split ("train", "tuning", "held_out")

The data columns are ``subject_id`` (int64), ``time`` (timestamp[us], null for static facts such as sex),
``code`` (string), ``numeric_value`` (float32, nullable) and ``text_value`` (large_string, nullable).
Extra columns are allowed; MIMIC-IV's converter, for example, keeps ``hadm_id`` next to each row.

How MEDS rows become this package's objects
-------------------------------------------
Patients. The row with code ``MEDS_BIRTH`` gives the birth date, a ``MEDS_DEATH`` row the death date, and the
static rows ``GENDER//<value>`` and ``RACE//<value>`` give sex and race.

Events. Every other row that has a time becomes a :class:`MedicalEvent`. A MEDS code is a single string,
while a ``MedicalEvent`` carries a code, a code type (diagnosis, lab, ...) and a code system. Two code formats
are understood:

* ``"meds"``, for any MEDS dataset such as MIMIC-IV. The full MEDS code (``"DIAGNOSIS//ICD//10//I10"``) is
  kept as the event's code, so it stays unique across systems. The code type comes from the first segment
  (``DIAGNOSIS`` gives ``diagnosis``, ``LAB`` gives ``lab``, see :data:`CODE_TYPES`; anything else is the first
  segment in lower case), and the code system is ``"MEDS"``, because the code string already says which
  system it belongs to.
* ``"ehrsequencing"``, for datasets written by :func:`write_meds`. Codes are written as
  ``"<TYPE>//<SYSTEM>//<code>"`` (for example ``"DIAGNOSIS//SNOMED//414545008"``) and read back into exactly
  the code, type and system they started from.

The format is chosen from ``metadata/dataset.json``: a dataset whose ``etl_name`` is ``"ehrsequencing"`` was
written here; any other is read as ``"meds"``.

Encounters. Visits are grouped by encounter when the events carry one (see :class:`VisitGrouper`). MEDS has no
encounter column of its own, so it comes from an extra column: ``encounter_id`` in files written here, and
for example ``hadm_id`` for MIMIC-IV (pass ``encounter_column="hadm_id"``).

Two things do not survive a round trip exactly. MEDS stores values as float32, so a value written and read
back can differ after about the seventh significant digit. And MEDS subject ids are integers: the writer
numbers subjects 0, 1, 2, ... in sorted order of their original ids and saves the pairs in
``metadata/ehrsequencing_subject_ids.parquet``, which the reader uses to give back the original ids. Without
that file, a patient's id is ``str(subject_id)``.
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .base import BaseEHRAdapter, MedicalEvent, PatientInfo

logger = logging.getLogger(__name__)


MEDS_VERSION = '0.4.1'
ETL_NAME = 'ehrsequencing'
BIRTH_CODE = 'MEDS_BIRTH'
DEATH_CODE = 'MEDS_DEATH'
SEPARATOR = '//'
GENDER_PREFIX = 'GENDER//'
RACE_PREFIX = 'RACE//'
SUBJECT_ID_MAP = 'ehrsequencing_subject_ids.parquet'

DATA_SCHEMA = pa.schema([
    ('subject_id', pa.int64()),
    ('time', pa.timestamp('us')),
    ('code', pa.string()),
    ('numeric_value', pa.float32()),
    ('text_value', pa.large_string()),
])

CODE_METADATA_SCHEMA = pa.schema([
    ('code', pa.string()),
    ('description', pa.string()),
    ('parent_codes', pa.list_(pa.string())),
])

SUBJECT_SPLIT_SCHEMA = pa.schema([
    ('subject_id', pa.int64()),
    ('split', pa.string()),
])

# First segment of a MEDS code -> this package's code type, for datasets written elsewhere.
CODE_TYPES = {
    'DIAGNOSIS': 'diagnosis',
    'LAB': 'lab',
    'PROCEDURE': 'procedure',
    'MEDICATION': 'medication',
    'VITAL': 'vital',
}


def parse_meds_code(code: str, code_format: str) -> Tuple[str, str, str]:
    """Split a MEDS code into (code, code_type, code_system) for a :class:`MedicalEvent`.

    >>> parse_meds_code('DIAGNOSIS//SNOMED//414545008', 'ehrsequencing')
    ('414545008', 'diagnosis', 'SNOMED')
    >>> parse_meds_code('DIAGNOSIS//ICD//10//I10', 'meds')
    ('DIAGNOSIS//ICD//10//I10', 'diagnosis', 'MEDS')
    >>> parse_meds_code('HOSPITAL_ADMISSION//EW EMER.', 'meds')
    ('HOSPITAL_ADMISSION//EW EMER.', 'hospital_admission', 'MEDS')
    """
    if code_format == 'ehrsequencing':
        parts = code.split(SEPARATOR, 2)
        if len(parts) != 3:
            raise ValueError(f"Code {code!r} is not of the form TYPE//SYSTEM//CODE written by write_meds")
        code_type, code_system, original = parts
        return original, code_type.lower(), code_system
    if code_format == 'meds':
        first = code.split(SEPARATOR, 1)[0]
        return code, CODE_TYPES.get(first, first.lower()), 'MEDS'
    raise ValueError(f"Unknown code format {code_format!r}; expected 'meds' or 'ehrsequencing'")


class MEDSAdapter(BaseEHRAdapter):
    """Read a MEDS dataset into this package's patients and events.

    Args:
        data_path: The MEDS root folder, which holds ``data/`` and usually ``metadata/``.
        encounter_column: Extra data column that identifies the encounter (``"hadm_id"`` for MIMIC-IV).
            Defaults to ``"encounter_id"`` for datasets written by :func:`write_meds`, otherwise none.
        unit_column: Extra data column with the unit of a value. Defaults to ``"unit"`` for datasets written
            by :func:`write_meds`, otherwise none.
        code_format: ``"meds"`` or ``"ehrsequencing"``; see the module docstring. Chosen from
            ``metadata/dataset.json`` when not given.

    Everything is read into memory as Python objects, which suits cohorts of up to a few hundred thousand
    patients on a machine with enough memory. Select subjects with ``patient_ids`` to read less.

    Example:
        >>> adapter = MEDSAdapter('/data/mimiciv_meds', encounter_column='hadm_id')
        >>> patients = adapter.load_patients()
        >>> events = adapter.load_events(patient_ids=[p.patient_id for p in patients[:100]])
    """

    def __init__(
        self,
        data_path: str,
        encounter_column: Optional[str] = None,
        unit_column: Optional[str] = None,
        code_format: Optional[str] = None,
        **kwargs
    ):
        super().__init__(data_path, **kwargs)
        self.root = Path(data_path)
        self.dataset_metadata = self._read_dataset_metadata()
        written_here = self.dataset_metadata.get('etl_name') == ETL_NAME
        self.code_format = code_format or ('ehrsequencing' if written_here else 'meds')

        self._files = sorted(str(p) for p in (self.root / 'data').rglob('*.parquet'))
        schema = pa.unify_schemas([pq.read_schema(f) for f in self._files])
        self._dataset = ds.dataset(self._files, schema=schema, format='parquet')
        columns = set(schema.names)
        missing = {'subject_id', 'time', 'code'} - columns
        if missing:
            raise ValueError(f"{self.root} is not a MEDS dataset: data columns {sorted(missing)} are missing")

        self.encounter_column = self._optional_column(
            encounter_column, 'encounter_id' if written_here else None, columns)
        self.unit_column = self._optional_column(unit_column, 'unit' if written_here else None, columns)
        self._has_numeric_value = 'numeric_value' in columns

        self._source_ids, self._subject_ids = self._read_subject_id_map()
        self._code_cache: Dict[str, Tuple[str, str, str]] = {}

    # ------------------------------------------------------------------ setup

    def _validate_data_path(self) -> None:
        data_dir = Path(self.data_path) / 'data'
        if not data_dir.is_dir():
            raise FileNotFoundError(f"No data/ folder in {self.data_path}; a MEDS root holds data/ and metadata/")
        if not any(data_dir.rglob('*.parquet')):
            raise FileNotFoundError(f"No parquet files under {data_dir}")

    @staticmethod
    def _optional_column(requested: Optional[str], default: Optional[str], columns: set) -> Optional[str]:
        if requested is not None:
            if requested not in columns:
                raise ValueError(f"Column {requested!r} is not in the MEDS data (columns: {sorted(columns)})")
            return requested
        return default if default in columns else None

    def _read_dataset_metadata(self) -> Dict[str, Any]:
        path = self.root / 'metadata' / 'dataset.json'
        return json.loads(path.read_text()) if path.exists() else {}

    def _read_subject_id_map(self) -> Tuple[Optional[Dict[int, str]], Optional[Dict[str, int]]]:
        path = self.root / 'metadata' / SUBJECT_ID_MAP
        if not path.exists():
            return None, None
        table = pq.read_table(path).to_pandas()
        source_ids = dict(zip(table['subject_id'].astype(int), table['source_id'].astype(str)))
        return source_ids, {v: k for k, v in source_ids.items()}

    # ----------------------------------------------------------------- reading

    def _patient_id(self, subject_id: int) -> str:
        if self._source_ids is not None:
            return self._source_ids[subject_id]
        return str(subject_id)

    def _subject_filter(self, patient_ids: Optional[List[str]]) -> Optional[ds.Expression]:
        if patient_ids is None:
            return None
        if self._subject_ids is not None:
            subject_ids = [self._subject_ids[p] for p in patient_ids if p in self._subject_ids]
        else:
            subject_ids = [int(p) for p in patient_ids]
        return ds.field('subject_id').isin(subject_ids)

    def _read(self, columns: List[str], *filters: Optional[ds.Expression]) -> pd.DataFrame:
        expression = None
        for f in filters:
            if f is not None:
                expression = f if expression is None else expression & f
        return self._dataset.to_table(columns=columns, filter=expression).to_pandas()

    def subject_ids(self) -> List[int]:
        """All MEDS subject ids, in the order they appear in the data files."""
        table = self._dataset.to_table(columns=['subject_id'])
        return pc.unique(table['subject_id']).to_pylist()

    def load_patients(
        self,
        patient_ids: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[PatientInfo]:
        """Patients with birth, death, sex and race from their MEDS rows.

        ``limit`` keeps the first subjects in the order of the data files, which differs from the order of
        the source files (``patients.csv`` for Synthea): use ``patient_ids`` to pick the same patients across
        formats.
        """
        if patient_ids is None:
            subject_ids = self.subject_ids()
            if limit:
                subject_ids = subject_ids[:limit]
            selected = ds.field('subject_id').isin(subject_ids) if limit else None
        else:
            selected = self._subject_filter(patient_ids)
            subject_ids = None

        code = ds.field('code')
        demographic = ((code == BIRTH_CODE) | pc.starts_with(code, DEATH_CODE)
                       | pc.starts_with(code, GENDER_PREFIX) | pc.starts_with(code, RACE_PREFIX))
        rows = self._read(['subject_id', 'time', 'code'], selected, demographic)

        if subject_ids is None:
            subject_ids = list(dict.fromkeys(self._read(['subject_id'], selected)['subject_id'].tolist()))

        info: Dict[int, Dict[str, Any]] = {s: {} for s in subject_ids}
        for subject_id, time, code_value in zip(rows['subject_id'], rows['time'], rows['code']):
            fields = info.setdefault(int(subject_id), {})
            if code_value == BIRTH_CODE and pd.notna(time):
                fields['birth_date'] = pd.Timestamp(time)
            elif code_value.startswith(DEATH_CODE) and pd.notna(time):
                fields['death_date'] = pd.Timestamp(time)
            elif code_value.startswith(GENDER_PREFIX):
                fields['gender'] = code_value[len(GENDER_PREFIX):]
            elif code_value.startswith(RACE_PREFIX):
                fields['race'] = code_value[len(RACE_PREFIX):]

        patients = [PatientInfo(patient_id=self._patient_id(s), **fields) for s, fields in info.items()]
        logger.info(f"Loaded {len(patients)} patients from MEDS")
        return patients

    def _parse(self, code: str) -> Tuple[str, str, str]:
        parsed = self._code_cache.get(code)
        if parsed is None:
            parsed = self._code_cache[code] = parse_meds_code(code, self.code_format)
        return parsed

    def load_events(
        self,
        patient_ids: Optional[List[str]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        code_types: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[MedicalEvent]:
        """Every timed row except birth and death, as events sorted by (patient_id, timestamp)."""
        code = ds.field('code')
        time = ds.field('time')
        filters = [
            self._subject_filter(patient_ids),
            time.is_valid(),
            ~((code == BIRTH_CODE) | pc.starts_with(code, DEATH_CODE)),
            (time >= pa.scalar(pd.Timestamp(start_date), pa.timestamp('us'))) if start_date else None,
            (time <= pa.scalar(pd.Timestamp(end_date), pa.timestamp('us'))) if end_date else None,
        ]
        columns = ['subject_id', 'time', 'code']
        if self._has_numeric_value:
            columns.append('numeric_value')
        for extra in (self.encounter_column, self.unit_column):
            if extra:
                columns.append(extra)
        rows = self._read(columns, *filters)

        n = len(rows)
        values = rows['numeric_value'] if self._has_numeric_value else pd.Series([None] * n)
        encounters = rows[self.encounter_column] if self.encounter_column else pd.Series([None] * n)
        units = rows[self.unit_column] if self.unit_column else pd.Series([None] * n)

        events = []
        for subject_id, ts, code_value, value, encounter, unit in zip(
                rows['subject_id'], rows['time'], rows['code'], values, encounters, units):
            original, code_type, code_system = self._parse(code_value)
            if code_types and code_type not in code_types:
                continue
            events.append(MedicalEvent(
                patient_id=self._patient_id(int(subject_id)),
                timestamp=pd.Timestamp(ts),
                code=original,
                code_type=code_type,
                code_system=code_system,
                value=float(value) if value is not None and pd.notna(value) else None,
                unit=str(unit) if unit is not None and pd.notna(unit) else None,
                encounter_id=_encounter_str(encounter),
            ))

        events.sort(key=lambda e: (e.patient_id, e.timestamp))
        if limit:
            events = events[:limit]
        logger.info(f"Loaded {len(events)} events from MEDS")
        return events

    def load_splits(self) -> Dict[str, str]:
        """Patient id -> split name ("train", "tuning", "held_out"), or an empty dict without a split file."""
        path = self.root / 'metadata' / 'subject_splits.parquet'
        if not path.exists():
            return {}
        table = pq.read_table(path).to_pandas()
        return {self._patient_id(int(s)): str(split) for s, split in zip(table['subject_id'], table['split'])}

    def get_statistics(self) -> Dict[str, Any]:
        table = self._dataset.to_table(columns=['subject_id', 'time', 'code'])
        timed = table.filter(pc.is_valid(table['time']))
        counts = Counter()
        for code_value, count in Counter(timed['code'].to_pylist()).items():
            counts[self._parse(code_value)[1] if code_value != BIRTH_CODE
                   and not code_value.startswith(DEATH_CODE) else 'demographic'] += count
        per_subject = pd.Series(timed['subject_id'].to_pylist()).value_counts()
        return {
            'num_patients': len(pc.unique(table['subject_id'])),
            'num_events': timed.num_rows,
            'date_range': (pc.min(timed['time']).as_py(), pc.max(timed['time']).as_py()),
            'code_types': dict(counts),
            'events_per_patient': {
                'mean': float(per_subject.mean()), 'median': float(per_subject.median()),
                'std': float(per_subject.std()),
            },
        }


def _encounter_str(value: Any) -> Optional[str]:
    """Encounter ids as strings; integer-valued ids (MIMIC's hadm_id is read as float when it has nulls) lose the '.0'."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def write_meds(
    patients: Iterable[PatientInfo],
    events: Iterable[MedicalEvent],
    output_dir: str,
    dataset_name: str,
    splits: Optional[Dict[str, str]] = None,
    subjects_per_shard: int = 10_000,
    overwrite: bool = False,
) -> Path:
    """Write patients and events as a MEDS 0.4 dataset that :class:`MEDSAdapter` reads back.

    Args:
        patients: Demographics; birth and death become ``MEDS_BIRTH`` and ``MEDS_DEATH`` rows, sex and race
            static ``GENDER//`` and ``RACE//`` rows.
        events: Events; each becomes a row with code ``"<TYPE>//<SYSTEM>//<code>"``, its value as
            ``numeric_value``, and its encounter and unit in the extra columns ``encounter_id`` and ``unit``.
        output_dir: MEDS root to create.
        dataset_name: Name stored in ``metadata/dataset.json``.
        splits: Optional patient id -> split name, written to ``metadata/subject_splits.parquet``.
        subjects_per_shard: Subjects per data file.
        overwrite: Replace an existing, non-empty ``output_dir``.

    Returns:
        The MEDS root.
    """
    patient_frame = pd.DataFrame([(p.patient_id, p.birth_date, p.gender, p.race, p.death_date) for p in patients],
                                 columns=PATIENT_FRAME_COLUMNS)
    event_frame = pd.DataFrame(
        [(e.patient_id, e.timestamp, e.code, e.code_type, e.code_system, e.value, e.unit, e.encounter_id,
          (e.metadata or {}).get('description')) for e in events],
        columns=EVENT_FRAME_COLUMNS)
    return write_meds_frame(patient_frame, event_frame, output_dir, dataset_name, splits=splits,
                            subjects_per_shard=subjects_per_shard, overwrite=overwrite)


PATIENT_FRAME_COLUMNS = ['patient_id', 'birth_date', 'gender', 'race', 'death_date']
EVENT_FRAME_COLUMNS = ['patient_id', 'timestamp', 'code', 'code_type', 'code_system', 'value', 'unit',
                       'encounter_id', 'description']


def write_meds_frame(
    patients: pd.DataFrame,
    events: pd.DataFrame,
    output_dir: str,
    dataset_name: str,
    splits: Optional[Dict[str, str]] = None,
    subjects_per_shard: int = 10_000,
    overwrite: bool = False,
) -> Path:
    """Write a MEDS dataset from two tables, for datasets too large to hold as Python objects.

    ``patients`` has the columns :data:`PATIENT_FRAME_COLUMNS` and ``events`` the columns
    :data:`EVENT_FRAME_COLUMNS` (``description`` may be missing): the fields of :class:`PatientInfo` and
    :class:`MedicalEvent`, one row each. The output is exactly what :func:`write_meds` writes for the same
    patients and events; the other arguments are as there.
    """
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{root} exists and is not empty; pass overwrite=True to replace it")
        for path in sorted(root.rglob('*'), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
    (root / 'data').mkdir(parents=True, exist_ok=True)
    (root / 'metadata').mkdir(parents=True, exist_ok=True)

    events = events.copy()
    if 'description' not in events:
        events['description'] = None
    for column in ('code_type', 'code_system'):
        bad = events[column].astype(str).str.contains(SEPARATOR, regex=False)
        if bad.any():
            raise ValueError(f"Code type and system must not contain {SEPARATOR!r}: "
                             f"{events.loc[bad, column].iloc[0]!r}")
    source_ids = sorted(set(patients['patient_id']) | set(events['patient_id']))
    subject_of = pd.Series(range(len(source_ids)), index=source_ids)

    def nullable(values):
        return pd.Series(values, dtype=object).where(pd.notna(values), None)

    static = []
    pid = subject_of[patients['patient_id']].to_numpy()
    for column, prefix in (('gender', GENDER_PREFIX), ('race', RACE_PREFIX)):
        present = patients[column].notna() & (patients[column].astype(str) != '')
        static.append(pd.DataFrame({'subject_id': pid[present.to_numpy()], 'time': pd.NaT,
                                    'code': prefix + patients.loc[present, column].astype(str)}))
    for column, code in (('birth_date', BIRTH_CODE), ('death_date', DEATH_CODE)):
        present = patients[column].notna()
        static.append(pd.DataFrame({'subject_id': pid[present.to_numpy()],
                                    'time': pd.to_datetime(patients.loc[present, column]).to_numpy(), 'code': code}))
    # Order of the per-patient rows before the time sort: gender, race, birth, death per patient, as write_meds does.
    rank = {GENDER_PREFIX: 0, RACE_PREFIX: 1, BIRTH_CODE: 2, DEATH_CODE: 3}
    static = pd.concat(static, ignore_index=True)
    static['rank'] = static['code'].map(lambda c: rank.get(c, rank.get(c[:len(GENDER_PREFIX)], 1)))
    static = static.sort_values(['subject_id', 'rank'], kind='stable').drop(columns='rank')
    static['numeric_value'] = np.nan
    static['encounter_id'] = pd.Series([None] * len(static), dtype=object, index=static.index)
    static['unit'] = pd.Series([None] * len(static), dtype=object, index=static.index)

    codes = (events['code_type'].astype(str).str.upper() + SEPARATOR + events['code_system'].astype(str)
             + SEPARATOR + events['code'].astype(str))
    values = pd.to_numeric(events['value'], errors='coerce')
    dynamic = pd.DataFrame({
        'subject_id': subject_of[events['patient_id']].to_numpy(),
        'time': pd.to_datetime(events['timestamp']).to_numpy(),
        'code': codes.to_numpy(),
        'numeric_value': values.to_numpy(),
        'encounter_id': nullable(events['encounter_id'].map(_encounter_str)).to_numpy(),
        'unit': nullable(events['unit']).to_numpy(),
    })
    frame = pd.concat([static, dynamic], ignore_index=True)
    frame['time'] = pd.to_datetime(frame['time']).astype('datetime64[us]')
    frame['numeric_value'] = frame['numeric_value'].astype(float)
    # Static rows (no time) first, then by time; a stable sort keeps the input order of simultaneous events.
    frame = frame.sort_values(['subject_id', 'time'], na_position='first', kind='stable')

    descriptions = (pd.DataFrame({'code': codes, 'description': events['description']})
                    .dropna(subset=['description']).drop_duplicates('code').set_index('code')['description'])
    all_codes = sorted(set(frame['code']))

    schema = pa.schema(list(DATA_SCHEMA) + [('encounter_id', pa.string()), ('unit', pa.string())])
    frame['text_value'] = None
    frame = frame[schema.names]

    for shard, start in enumerate(range(0, len(source_ids), subjects_per_shard)):
        in_shard = frame['subject_id'].between(start, start + subjects_per_shard - 1)
        table = pa.Table.from_pandas(frame[in_shard], schema=schema, preserve_index=False)
        pq.write_table(table, root / 'data' / f'{shard}.parquet')

    pq.write_table(pa.table({'code': all_codes, 'description': [descriptions.get(c) for c in all_codes],
                             'parent_codes': [None] * len(all_codes)}, schema=CODE_METADATA_SCHEMA),
                   root / 'metadata' / 'codes.parquet')
    pq.write_table(pa.table({'subject_id': list(range(len(source_ids))), 'source_id': source_ids},
                            schema=pa.schema([('subject_id', pa.int64()), ('source_id', pa.string())])),
                   root / 'metadata' / SUBJECT_ID_MAP)
    if splits:
        ids = [int(subject_of[p]) for p in splits]
        pq.write_table(pa.table({'subject_id': ids, 'split': list(splits.values())}, schema=SUBJECT_SPLIT_SCHEMA),
                       root / 'metadata' / 'subject_splits.parquet')

    from ehrsequencing import __version__
    (root / 'metadata' / 'dataset.json').write_text(json.dumps({
        'dataset_name': dataset_name,
        'etl_name': ETL_NAME,
        'etl_version': __version__,
        'meds_version': MEDS_VERSION,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'other_extension_columns': ['encounter_id', 'unit'],
    }, indent=2))

    logger.info(f"Wrote {len(frame)} rows for {len(source_ids)} subjects to {root}")
    return root
