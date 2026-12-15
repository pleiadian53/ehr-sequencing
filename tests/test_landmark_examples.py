"""Landmark examples: what the model may see, what it is asked, and who is asked."""

from datetime import datetime, timedelta

import pytest

from ehrsequencing.data import MedicalEvent, landmark_examples

TARGET = 'I25.9'
LANDMARK = datetime(2020, 1, 1)
END = datetime(2025, 1, 1)


def event(day, code='visit', patient='p', encounter=None):
    """An event `day` days after the landmark (negative = before it)."""
    return MedicalEvent(patient_id=patient, timestamp=LANDMARK + timedelta(days=day), code=code,
                        code_type='diagnosis', code_system='ICD10', encounter_id=encounter)


def ask(events, landmarks=(LANDMARK,), horizon_days=365, **kwargs):
    return landmark_examples(events, {TARGET}, landmarks, horizon_days, data_end=END, **kwargs)


def codes(example):
    return [c for visit in example.history for c in visit.get_all_codes()]


def test_history_stops_at_the_landmark():
    [ex] = ask([event(-30, 'a'), event(-1, 'b'), event(0, 'c'), event(40, 'd')])
    assert codes(ex) == ['a', 'b']


def test_stay_that_crosses_the_landmark_is_cut():
    """A hospital stay that began before the landmark shows only what was recorded before it."""
    [ex] = ask([event(-2, 'admitted', encounter='stay'), event(3, TARGET, encounter='stay')])
    assert codes(ex) == ['admitted']
    assert ex.label == 1


@pytest.mark.parametrize('day, label', [(0, 1), (364, 1), (365, 0), (800, 0)])
def test_label_is_first_target_within_the_horizon(day, label):
    [ex] = ask([event(-10), event(day, TARGET)])
    assert ex.label == label


def test_no_target_means_label_zero():
    [ex] = ask([event(-10)])
    assert ex.label == 0


def test_patients_who_already_have_the_target_are_not_asked():
    assert ask([event(-10, TARGET), event(50, TARGET)]) == []


def test_patients_without_enough_history_are_not_asked():
    assert ask([event(10, TARGET)]) == []
    assert ask([event(-10, 'a')], min_visits=2) == []


def test_one_patient_can_be_asked_at_several_landmarks():
    later = LANDMARK + timedelta(days=365)
    events = [event(-10, 'a'), event(100, 'b'), event(400, TARGET), event(-5, 'c', patient='q')]
    found = {(ex.patient_id, ex.landmark): (codes(ex), ex.label) for ex in ask(events, [LANDMARK, later])}
    assert found == {
        ('p', LANDMARK): (['a'], 0), ('p', later): (['a', 'b'], 1),
        ('q', LANDMARK): (['c'], 0), ('q', later): (['c'], 0),
    }


def test_landmark_without_a_full_horizon_is_an_error():
    """Otherwise patients diagnosed early would be kept and everyone else would look healthy."""
    with pytest.raises(ValueError, match='horizon'):
        ask([event(-10)], landmarks=[END - timedelta(days=100)])
