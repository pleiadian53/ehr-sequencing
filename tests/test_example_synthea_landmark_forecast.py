"""Run examples/survival_analysis/synthea_landmark_forecast.py on a small made-up cohort, so that it keeps working."""

import runpy
import sys
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).parents[1] / 'examples' / 'survival_analysis' / 'synthea_landmark_forecast.py'


def test_script_runs_and_scores_every_model(synthea_dir, tmp_path, monkeypatch):
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--data-dir', str(synthea_dir), '--output-dir', str(out),
                                      '--num-epochs', '1', '--device', 'cpu'])
    runpy.run_path(str(SCRIPT), run_name='__main__')
    
    scores = pd.read_csv(out / 'test_scores.csv', index_col='model')
    assert list(scores.index) == ['Age and sex', 'Age, sex and codes, no order', 'LSTM']
    assert scores['auc'].between(0, 1).all()
    assert (out / 'final_model.pt').exists()


CONVERT = Path(__file__).parents[1] / 'scripts' / 'data' / 'synthea_to_meds.py'


def run(argv, monkeypatch, script=SCRIPT):
    monkeypatch.setattr(sys, 'argv', [str(script)] + argv)
    runpy.run_path(str(script), run_name='__main__')


def test_meds_input_gives_the_same_scores(synthea_dir, tmp_path, monkeypatch):
    """The cohort converted to MEDS gives the same questions, hence the same scores, as the CSV files."""
    meds = tmp_path / 'meds'
    run(['--synthea-dir', str(synthea_dir), '--output-dir', str(meds)], monkeypatch, script=CONVERT)
    
    common = ['--num-epochs', '1', '--device', 'cpu']
    run(['--data-dir', str(synthea_dir), '--output-dir', str(tmp_path / 'csv_out')] + common, monkeypatch)
    run(['--data-dir', str(meds), '--data-format', 'meds', '--output-dir', str(tmp_path / 'meds_out')] + common,
        monkeypatch)
    
    from_csv = pd.read_csv(tmp_path / 'csv_out' / 'test_scores.csv', index_col='model')
    from_meds = pd.read_csv(tmp_path / 'meds_out' / 'test_scores.csv', index_col='model')
    pd.testing.assert_frame_equal(from_csv, from_meds)
