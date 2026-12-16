"""
Synthea adapter for loading synthetic EHR data.

Synthea (https://github.com/synthetichealth/synthea) generates realistic
synthetic patient data in CSV format. This adapter loads and normalizes
Synthea data into the standardized MedicalEvent format.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any
import logging

from .base import BaseEHRAdapter, MedicalEvent, PatientInfo

logger = logging.getLogger(__name__)


class SyntheaAdapter(BaseEHRAdapter):
    """
    Adapter for Synthea synthetic EHR data.
    
    Expected directory structure:
        data_path/
            ├── patients.csv
            ├── encounters.csv
            ├── conditions.csv
            ├── observations.csv
            ├── medications.csv
            └── procedures.csv
    
    Example:
        >>> adapter = SyntheaAdapter('data/synthea/')
        >>> patients = adapter.load_patients(limit=100)
        >>> events = adapter.load_events(patient_ids=[p.patient_id for p in patients])
        >>> stats = adapter.get_statistics()
    """
    
    REQUIRED_FILES = [
        'patients.csv',
        'encounters.csv',
        'conditions.csv',
        'observations.csv',
        'medications.csv',
        'procedures.csv'
    ]
    
    def __init__(self, data_path: str, **kwargs):
        """
        Initialize Synthea adapter.
        
        Args:
            data_path: Path to Synthea data directory
            **kwargs: Additional configuration options
        """
        self.data_dir = Path(data_path)
        self._cache = {}
        super().__init__(data_path, **kwargs)
    
    def _validate_data_path(self) -> None:
        """Validate that Synthea data directory exists and contains required files."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        if not self.data_dir.is_dir():
            raise ValueError(f"Data path is not a directory: {self.data_dir}")
        
        missing_files = []
        for file in self.REQUIRED_FILES:
            if not (self.data_dir / file).exists():
                missing_files.append(file)
        
        if missing_files:
            raise FileNotFoundError(
                f"Missing required Synthea files: {', '.join(missing_files)}"
            )
        
        logger.info(f"Validated Synthea data directory: {self.data_dir}")
    
    def load_patients(
        self,
        patient_ids: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[PatientInfo]:
        """
        Load patient demographics from patients.csv.

        Args:
            patient_ids: Optional list of patient IDs to load
            limit: Optional limit on number of patients

        Returns:
            List of PatientInfo objects, in the file's order
        """
        df = pd.read_csv(self.data_dir / 'patients.csv')

        if patient_ids:
            df = df[df['Id'].isin(patient_ids)]
        if limit:
            df = df.head(limit)

        birth = _optional_dates(df, 'BIRTHDATE')
        death = _optional_dates(df, 'DEATHDATE')
        patients = [
            PatientInfo(
                patient_id=pid,
                birth_date=b,
                gender=g,
                race=r,
                death_date=d,
                metadata={'ethnicity': e, 'city': c, 'state': st},
            )
            for pid, b, g, r, d, e, c, st in zip(
                df['Id'].astype(str).tolist(), birth,
                _optional_strings(df, 'GENDER'), _optional_strings(df, 'RACE'), death,
                _optional_strings(df, 'ETHNICITY'), _optional_strings(df, 'CITY'),
                _optional_strings(df, 'STATE'),
            )
        ]

        logger.info(f"Loaded {len(patients)} patients")
        return patients

    def load_events(
        self,
        patient_ids: Optional[List[str]] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        code_types: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[MedicalEvent]:
        """
        Load medical events from all Synthea CSV files.

        Each table is read and converted one column at a time: dates are parsed,
        codes turned into strings and lab values into numbers for the whole
        column at once. The four tables are then stacked, filtered by date,
        sorted, cut to ``limit``, and only then turned into ``MedicalEvent``
        objects, one per remaining row. Building the objects row by row from the
        start, as an earlier version did, spent most of its time in pandas'
        per-row machinery: about six minutes for the 1.2 million rows of 1,151
        patients, against seconds now.

        Args:
            patient_ids: Optional list of patient IDs
            start_date: Optional start date filter
            end_date: Optional end date filter
            code_types: Optional list of code types (diagnosis, lab, medication,
                procedure, vital). Asking for 'lab' or 'vital' loads the whole
                observations table, both kinds included.
            limit: Optional limit on number of events

        Returns:
            List of MedicalEvent objects, sorted by (patient_id, timestamp).
            Events with the same patient and time keep the order of the tables
            (conditions, observations, medications, procedures) and of the rows
            within each table.
        """
        frames = []
        if not code_types or 'diagnosis' in code_types:
            frames.append(self._conditions(patient_ids))
        if not code_types or 'lab' in code_types or 'vital' in code_types:
            frames.append(self._observations(patient_ids))
        if not code_types or 'medication' in code_types:
            frames.append(self._medications(patient_ids))
        if not code_types or 'procedure' in code_types:
            frames.append(self._procedures(patient_ids))
        if not frames:
            return []

        events = pd.concat(frames, ignore_index=True)

        if start_date:
            events = events[events['timestamp'] >= start_date]
        if end_date:
            events = events[events['timestamp'] <= end_date]

        # A sort on two columns is a lexicographic sort, which is stable, so
        # ties keep the order in which the tables were stacked.
        events = events.sort_values(['patient_id', 'timestamp'])

        if limit:
            events = events.head(limit)

        result = [
            MedicalEvent(*row)
            for row in zip(*(events[column].tolist() for column in _EVENT_COLUMNS))
        ]
        logger.info(f"Loaded {len(result)} events")
        return result

    def _read_table(
        self, name: str, date_column: str, patient_ids: Optional[List[str]]
    ) -> pd.DataFrame:
        """Read one Synthea table, keep the requested patients and drop undated rows.

        Older Synthea releases date procedures with a DATE column where newer
        ones write START; when ``date_column`` is missing, DATE is used and
        renamed to ``date_column``.
        """
        df = pd.read_csv(self.data_dir / name)
        if date_column not in df and 'DATE' in df:
            df = df.rename(columns={'DATE': date_column})
        if patient_ids:
            df = df[df['PATIENT'].isin(patient_ids)]
        return df[df[date_column].notna()]

    def _conditions(self, patient_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Conditions (diagnoses) from conditions.csv, one row per event."""
        df = self._read_table('conditions.csv', 'START', patient_ids)
        metadata = [
            {'description': d} for d in _optional_strings(df, 'DESCRIPTION')
        ]
        return _event_frame(
            df, 'START', code_type='diagnosis', code_system='SNOMED', metadata=metadata
        )

    def _observations(self, patient_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Observations (labs, vitals) from observations.csv, one row per event.

        A row is a vital sign when its TYPE contains 'vital', otherwise a lab.
        VALUE becomes a number only when it is written as plain digits, with at
        most dots and minus signs among them; text answers such as a smoking
        status keep no value.
        """
        df = self._read_table('observations.csv', 'DATE', patient_ids)

        types = _optional_strings(df, 'TYPE')
        code_type = ['vital' if t is not None and 'vital' in t.lower() else 'lab'
                     for t in types]

        if 'VALUE' in df:
            raw = df['VALUE']
            text = raw.astype(str)
            plain_number = raw.notna() & text.str.replace('.', '', regex=False) \
                .str.replace('-', '', regex=False).str.isdigit()
            number = pd.to_numeric(text.where(plain_number), errors='coerce')
            value = number.astype(object).where(plain_number, None).tolist()
        else:
            value = [None] * len(df)

        metadata = [
            {'description': d, 'type': t}
            for d, t in zip(_optional_strings(df, 'DESCRIPTION'), types)
        ]
        return _event_frame(
            df, 'DATE', code_type=code_type, code_system='LOINC', metadata=metadata,
            value=value, unit=_optional_strings(df, 'UNITS'),
        )

    def _medications(self, patient_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Medications from medications.csv, one row per event (the start date)."""
        df = self._read_table('medications.csv', 'START', patient_ids)
        stop = _optional_dates(df, 'STOP', drop_timezone=True)
        metadata = [
            {'description': d, 'stop_date': s, 'reason_code': r}
            for d, s, r in zip(
                _optional_strings(df, 'DESCRIPTION'), stop,
                _optional_strings(df, 'REASONCODE'),
            )
        ]
        return _event_frame(
            df, 'START', code_type='medication', code_system='RXNORM', metadata=metadata
        )

    def _procedures(self, patient_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Procedures from procedures.csv, one row per event."""
        df = self._read_table('procedures.csv', 'START', patient_ids)
        metadata = [
            {'description': d, 'reason_code': r}
            for d, r in zip(
                _optional_strings(df, 'DESCRIPTION'), _optional_strings(df, 'REASONCODE')
            )
        ]
        return _event_frame(
            df, 'START', code_type='procedure', code_system='SNOMED', metadata=metadata
        )

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get dataset statistics.
        
        Returns:
            Dictionary with comprehensive statistics
        """
        # Load all data
        patients = self.load_patients()
        events = self.load_events()
        
        # Basic counts
        num_patients = len(patients)
        num_events = len(events)
        
        # Date range
        timestamps = [e.timestamp for e in events]
        date_range = (min(timestamps), max(timestamps)) if timestamps else (None, None)
        
        # Code type distribution
        code_types = {}
        for event in events:
            code_types[event.code_type] = code_types.get(event.code_type, 0) + 1
        
        # Code system distribution
        code_systems = {}
        for event in events:
            code_systems[event.code_system] = code_systems.get(event.code_system, 0) + 1
        
        # Events per patient
        events_per_patient = {}
        for event in events:
            events_per_patient[event.patient_id] = events_per_patient.get(event.patient_id, 0) + 1
        
        event_counts = list(events_per_patient.values())
        
        stats = {
            'num_patients': num_patients,
            'num_events': num_events,
            'date_range': date_range,
            'code_types': code_types,
            'code_systems': code_systems,
            'events_per_patient': {
                'mean': sum(event_counts) / len(event_counts) if event_counts else 0,
                'median': sorted(event_counts)[len(event_counts) // 2] if event_counts else 0,
                'min': min(event_counts) if event_counts else 0,
                'max': max(event_counts) if event_counts else 0
            },
            'unique_codes': len(set(e.code for e in events)),
            'encounters_with_id': sum(1 for e in events if e.encounter_id is not None)
        }
        
        return stats


# The fields of MedicalEvent, in the order its constructor takes them.
_EVENT_COLUMNS = [
    'patient_id', 'timestamp', 'code', 'code_type', 'code_system',
    'value', 'unit', 'encounter_id', 'metadata',
]


def _timestamps(column: pd.Series) -> pd.Series:
    """Parse ISO 8601 dates and times as naive timestamps.

    Synthea writes dates (``2017-05-28``) and UTC times (``2017-05-28T08:15:23Z``).
    Both become naive timestamps that keep the written clock time, so a
    date-only row and a timed row of the same day compare as expected.
    """
    return pd.to_datetime(column, utc=True, format='ISO8601').dt.tz_localize(None)


def _optional_strings(df: pd.DataFrame, column: str) -> List[Optional[str]]:
    """A column as strings, with None for missing cells or a missing column."""
    if column not in df:
        return [None] * len(df)
    values = df[column]
    return values.astype(str).astype(object).where(values.notna(), None).tolist()


def _optional_dates(
    df: pd.DataFrame, column: str, drop_timezone: bool = False
) -> List[Optional[pd.Timestamp]]:
    """A column as timestamps, with None for missing cells or a missing column."""
    if column not in df:
        return [None] * len(df)
    values = df[column]
    if drop_timezone:
        dates = _timestamps(values)
    else:
        dates = pd.to_datetime(values, format='ISO8601')
    return dates.astype(object).where(dates.notna(), None).tolist()


def _event_frame(
    df: pd.DataFrame,
    date_column: str,
    code_type,
    code_system: str,
    metadata: List[Dict[str, Any]],
    value: Optional[List[Optional[float]]] = None,
    unit: Optional[List[Optional[str]]] = None,
) -> pd.DataFrame:
    """One table's events as columns named after the MedicalEvent fields.

    Columns that may hold None are built as object columns, so pandas keeps
    None instead of turning it into NaN.
    """
    n = len(df)

    def column(values):
        return pd.Series(values if values is not None else [None] * n, dtype=object)

    return pd.DataFrame({
        'patient_id': df['PATIENT'].astype(str).tolist(),
        'timestamp': _timestamps(df[date_column]).tolist(),
        'code': df['CODE'].astype(str).tolist(),
        'code_type': code_type if isinstance(code_type, list) else [code_type] * n,
        'code_system': [code_system] * n,
        'value': column(value),
        'unit': column(unit),
        'encounter_id': column(_optional_strings(df, 'ENCOUNTER')),
        'metadata': column(metadata),
    })
