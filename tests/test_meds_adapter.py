"""MEDS reader and writer: Synthea -> MEDS -> events must give back the same patients, events and questions."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ehrsequencing.data import MEDSAdapter, SyntheaAdapter, landmark_examples, write_meds
from ehrsequencing.data.adapters.meds import DATA_SCHEMA, parse_meds_code


@pytest.fixture
def synthea_and_meds(rich_synthea_dir, tmp_path):
    synthea = SyntheaAdapter(str(rich_synthea_dir))
    patients = synthea.load_patients()
    events = synthea.load_events()
    root = write_meds(patients, events, str(tmp_path / 'meds'), dataset_name='fake synthea',
                      subjects_per_shard=25)
    return patients, events, MEDSAdapter(str(root))


def event_key(e):
    return (e.patient_id, e.timestamp, e.code, e.code_type, e.code_system, e.encounter_id, e.unit)


def test_round_trip_keeps_patients(synthea_and_meds):
    patients, _, meds = synthea_and_meds
    back = {p.patient_id: p for p in meds.load_patients()}
    assert set(back) == {p.patient_id for p in patients}
    for p in patients:
        q = back[p.patient_id]
        assert (q.birth_date, q.death_date, q.gender, q.race) == (p.birth_date, p.death_date, p.gender, p.race)
    assert back['p1'].death_date == pd.Timestamp('2020-03-15')


def test_round_trip_keeps_events_in_order(synthea_and_meds):
    _, events, meds = synthea_and_meds
    back = meds.load_events()
    assert [event_key(e) for e in back] == [event_key(e) for e in events]
    for e, f in zip(events, back):
        if e.value is None:
            assert f.value is None
        else:
            assert f.value == pytest.approx(e.value, rel=1e-6)   # MEDS stores values as float32
    assert any(e.encounter_id is None for e in back)            # the diagnosis without an encounter
    assert {e.code_type for e in back} >= {'diagnosis', 'lab', 'medication', 'procedure'}


def test_landmark_questions_are_identical(synthea_and_meds):
    _, events, meds = synthea_and_meds
    landmarks = [pd.Timestamp(f'{y}-01-01') for y in (2016, 2017, 2018)]

    def questions(evs):
        return [(ex.patient_id, ex.landmark, ex.label,
                 [(v.timestamp, sorted(v.get_all_codes())) for v in ex.history])
                for ex in landmark_examples(evs, {'414545008'}, landmarks, horizon_days=1095,
                                            data_end=pd.Timestamp('2021-12-31'))]

    expected = questions(events)
    assert expected and sum(q[2] for q in expected) > 0
    assert questions(meds.load_events()) == expected


def test_files_follow_the_meds_layout(synthea_and_meds):
    _, events, meds = synthea_and_meds
    root = meds.root
    shards = sorted((root / 'data').glob('*.parquet'))
    assert len(shards) == 3                                     # 60 subjects, 25 per shard

    seen = set()
    for shard in shards:
        table = pq.read_table(shard)
        for field in DATA_SCHEMA:
            assert table.schema.field(field.name).type == field.type
        frame = table.to_pandas()
        subjects = frame['subject_id'].tolist()
        # Each subject's rows are contiguous and in no other file.
        runs = [s for i, s in enumerate(subjects) if i == 0 or subjects[i - 1] != s]
        assert len(runs) == len(set(runs)) and not seen & set(runs)
        seen |= set(runs)
        for _, rows in frame.groupby('subject_id', sort=False):
            timed = rows['time'].dropna()
            assert timed.is_monotonic_increasing
            assert rows['time'].isna().sum() == rows['time'].iloc[:rows['time'].isna().sum()].isna().sum()

    codes = pq.read_table(root / 'metadata' / 'codes.parquet').to_pandas()
    all_codes = set(pd.concat(pq.read_table(s).to_pandas()['code'] for s in shards))
    assert set(codes['code']) == all_codes
    assert codes.set_index('code').loc['DIAGNOSIS//SNOMED//414545008', 'description'] == \
        'Ischemic heart disease (disorder)'

    meta = json.loads((root / 'metadata' / 'dataset.json').read_text())
    assert meta['etl_name'] == 'ehrsequencing' and meta['meds_version'].startswith('0.4')
    assert meds.code_format == 'ehrsequencing' and meds.encounter_column == 'encounter_id'


def test_select_patients_dates_and_types(synthea_and_meds):
    _, events, meds = synthea_and_meds
    chosen = ['p3', 'p10']
    assert {p.patient_id for p in meds.load_patients(patient_ids=chosen)} == set(chosen)
    assert {e.patient_id for e in meds.load_events(patient_ids=chosen)} == set(chosen)

    start, end = pd.Timestamp('2015-01-01'), pd.Timestamp('2016-12-31')
    window = meds.load_events(start_date=start, end_date=end, code_types=['diagnosis'])
    expected = [e for e in events if start <= e.timestamp <= end and e.code_type == 'diagnosis']
    assert [event_key(e) for e in window] == [event_key(e) for e in expected]

    assert len(meds.load_patients(limit=7)) == 7


def test_splits_round_trip(rich_synthea_dir, tmp_path):
    synthea = SyntheaAdapter(str(rich_synthea_dir))
    patients = synthea.load_patients()
    splits = {p.patient_id: ('train', 'tuning', 'held_out')[i % 3] for i, p in enumerate(patients)}
    root = write_meds(patients, synthea.load_events(), str(tmp_path / 'meds'), 'fake', splits=splits)
    assert MEDSAdapter(str(root)).load_splits() == splits


def test_refuses_to_overwrite(rich_synthea_dir, tmp_path):
    synthea = SyntheaAdapter(str(rich_synthea_dir))
    patients, events = synthea.load_patients(), synthea.load_events()
    out = str(tmp_path / 'meds')
    write_meds(patients, events, out, 'fake')
    with pytest.raises(FileExistsError):
        write_meds(patients, events, out, 'fake')
    write_meds(patients[:5], [e for e in events if e.patient_id in {p.patient_id for p in patients[:5]}],
               out, 'fake', overwrite=True)
    assert len(MEDSAdapter(out).load_patients()) == 5


def test_reads_a_dataset_written_elsewhere(tmp_path):
    """A MIMIC-IV-style MEDS table: integer subjects, full codes, hadm_id as the encounter, no id map."""
    us = pa.timestamp('us')
    t = pd.Timestamp
    table = pa.table({
        'subject_id': pa.array([7, 7, 7, 7, 7, 9, 9], pa.int64()),
        'time': pa.array([None, t('1950-04-01'), t('2150-01-02 08:00'), t('2150-01-02 09:30'),
                          t('2150-01-05'), None, t('1970-01-01')], us),
        'code': pa.array(['GENDER//F', 'MEDS_BIRTH', 'DIAGNOSIS//ICD//10//I10', 'LAB//50912//mg/dL',
                          'MEDS_DEATH', 'GENDER//M', 'MEDS_BIRTH'], pa.string()),
        'numeric_value': pa.array([None, None, None, 1.3, None, None, None], pa.float32()),
        'text_value': pa.array([None] * 7, pa.large_string()),
        'hadm_id': pa.array([None, None, 20001.0, 20001.0, None, None, None], pa.float64()),
    })
    (tmp_path / 'data' / 'train').mkdir(parents=True)
    pq.write_table(table, tmp_path / 'data' / 'train' / '0.parquet')

    meds = MEDSAdapter(str(tmp_path), encounter_column='hadm_id')
    assert meds.code_format == 'meds'
    patients = {p.patient_id: p for p in meds.load_patients()}
    assert set(patients) == {'7', '9'}
    assert patients['7'].gender == 'F' and patients['7'].death_date == t('2150-01-05')
    assert patients['9'].birth_date == t('1970-01-01') and patients['9'].death_date is None

    events = meds.load_events()
    assert [(e.patient_id, e.code, e.code_type, e.code_system, e.encounter_id) for e in events] == [
        ('7', 'DIAGNOSIS//ICD//10//I10', 'diagnosis', 'MEDS', '20001'),
        ('7', 'LAB//50912//mg/dL', 'lab', 'MEDS', '20001'),
    ]
    assert events[1].value == pytest.approx(1.3, rel=1e-6)
    assert meds.load_splits() == {}

    with pytest.raises(ValueError):
        MEDSAdapter(str(tmp_path), encounter_column='no_such_column')


def test_parse_meds_code():
    assert parse_meds_code('MEDICATION//RXNORM//314076', 'ehrsequencing') == ('314076', 'medication', 'RXNORM')
    assert parse_meds_code('HOSPITAL_ADMISSION//EW EMER.', 'meds') == \
        ('HOSPITAL_ADMISSION//EW EMER.', 'hospital_admission', 'MEDS')
    with pytest.raises(ValueError):
        parse_meds_code('GENDER//F', 'ehrsequencing')


def test_missing_data_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        MEDSAdapter(str(tmp_path))
