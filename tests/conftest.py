"""Shared fixtures: small made-up Synthea folders in the CSV layout Synthea writes."""

import pandas as pd
import pytest


def write_fake_synthea(path, n_patients=60, rich=False):
    """Write a made-up Synthea cohort to ``path`` and return it.

    Each patient has one encounter a year from 2012 to 2021 with a blood pressure reading; every third
    patient develops ischemic heart disease (SNOMED 414545008) in 2019.

    With ``rich=True`` the cohort also holds what a format conversion must preserve: a patient who dies,
    decimal and missing values, units, a diagnosis without an encounter, medications, procedures, and two
    events at the same moment.
    """
    patients, encounters, conditions, observations, medications, procedures = [], [], [], [], [], []
    for i in range(n_patients):
        pid = f'p{i}'
        died = rich and i == 1
        patients.append({'Id': pid, 'BIRTHDATE': f'{1940 + i % 30}-01-01',
                         'DEATHDATE': '2020-03-15' if died else None,
                         'GENDER': 'FM'[i % 2], 'RACE': 'white' if i % 4 else 'black'})
        for year in range(2012, 2022):
            enc, day = f'{pid}_{year}', f'{year}-06-01T09:00:00Z'
            encounters.append({'Id': enc, 'PATIENT': pid, 'START': day})
            observations.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '8480-6', 'DATE': day,
                                 'DESCRIPTION': 'Systolic Blood Pressure', 'VALUE': '120', 'UNITS': 'mm[Hg]',
                                 'TYPE': 'numeric'})
            if rich:
                observations.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '4548-4', 'DATE': day,
                                     'DESCRIPTION': 'Hemoglobin A1c', 'VALUE': f'{5 + (i % 7) / 10:.1f}',
                                     'UNITS': '%', 'TYPE': 'numeric'})
                observations.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '72166-2', 'DATE': day,
                                     'DESCRIPTION': 'Tobacco smoking status', 'VALUE': 'Never smoked',
                                     'UNITS': None, 'TYPE': 'text'})
                if year % 3 == 0:
                    medications.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '314076', 'START': day,
                                        'DESCRIPTION': 'lisinopril 10 MG Oral Tablet'})
                    procedures.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '430193006', 'START': day,
                                       'DESCRIPTION': 'Medication reconciliation (procedure)'})
        if i % 3 == 0:
            conditions.append({'PATIENT': pid, 'ENCOUNTER': f'{pid}_2019', 'CODE': '414545008',
                               'START': '2019-06-01', 'DESCRIPTION': 'Ischemic heart disease (disorder)'})
        if rich and i % 5 == 0:
            conditions.append({'PATIENT': pid, 'ENCOUNTER': None, 'CODE': '59621000',
                               'START': '2015-02-03', 'DESCRIPTION': 'Essential hypertension (disorder)'})
    
    empty = pd.DataFrame(columns=['PATIENT', 'ENCOUNTER', 'CODE', 'START'])
    tables = {'patients': patients, 'encounters': encounters, 'conditions': conditions,
              'observations': observations, 'medications': medications or empty,
              'procedures': procedures or empty}
    for name, rows in tables.items():
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        frame.to_csv(path / f'{name}.csv', index=False)
    return path


@pytest.fixture
def synthea_dir(tmp_path):
    """60 patients with one encounter a year from 2012 to 2021. Every third one develops the disease in 2019."""
    folder = tmp_path / 'synthea'
    folder.mkdir()
    return write_fake_synthea(folder)


@pytest.fixture
def rich_synthea_dir(tmp_path):
    """The same cohort plus deaths, decimal and text values, units, medications and procedures."""
    folder = tmp_path / 'synthea_rich'
    folder.mkdir()
    return write_fake_synthea(folder, rich=True)
