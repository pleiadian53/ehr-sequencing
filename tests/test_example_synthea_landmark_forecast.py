"""Run examples/survival_analysis/synthea_landmark_forecast.py on a small made-up cohort, so that it keeps working."""

import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).parents[1] / 'examples' / 'survival_analysis' / 'synthea_landmark_forecast.py'


@pytest.fixture
def synthea_dir(tmp_path):
    """60 patients with one encounter a year from 2012 to 2021. Every third one develops the disease in 2019."""
    patients, encounters, conditions, observations = [], [], [], []
    for i in range(60):
        pid = f'p{i}'
        patients.append({'Id': pid, 'BIRTHDATE': f'{1940 + i % 30}-01-01', 'DEATHDATE': None,
                         'GENDER': 'FM'[i % 2], 'RACE': 'white'})
        for year in range(2012, 2022):
            enc, day = f'{pid}_{year}', f'{year}-06-01T09:00:00Z'
            encounters.append({'Id': enc, 'PATIENT': pid, 'START': day})
            observations.append({'PATIENT': pid, 'ENCOUNTER': enc, 'CODE': '8480-6', 'DATE': day, 'VALUE': '120'})
        if i % 3 == 0:
            conditions.append({'PATIENT': pid, 'ENCOUNTER': f'{pid}_2019', 'CODE': '414545008', 'START': '2019-06-01'})
    
    empty = pd.DataFrame(columns=['PATIENT', 'ENCOUNTER', 'CODE', 'START'])
    tables = {'patients': patients, 'encounters': encounters, 'conditions': conditions,
              'observations': observations, 'medications': empty, 'procedures': empty}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(tmp_path / f'{name}.csv', index=False)
    return tmp_path


def test_script_runs_and_scores_every_model(synthea_dir, tmp_path, monkeypatch):
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--data-dir', str(synthea_dir), '--output-dir', str(out),
                                      '--num-epochs', '1', '--device', 'cpu'])
    runpy.run_path(str(SCRIPT), run_name='__main__')
    
    scores = pd.read_csv(out / 'test_scores.csv', index_col='model')
    assert list(scores.index) == ['Age and sex', 'Age, sex and codes, no order', 'LSTM']
    assert scores['auc'].between(0, 1).all()
    assert (out / 'final_model.pt').exists()
