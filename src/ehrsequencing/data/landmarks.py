"""
Forecasting examples from coded events.

A forecasting question is asked on a date, the landmark: given everything recorded before this date,
will the patient receive a first diagnosis of the target disease within the horizon that follows?

The record is cut at the landmark before it is grouped into visits. A hospital stay that began before
the landmark and continued after it therefore shows only what was recorded before, so nothing from the
future can reach the model.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Collection, Iterable, List, Optional

from .adapters import MedicalEvent
from .visit_grouper import Visit, VisitGrouper


@dataclass
class LandmarkExample:
    """
    One patient, asked about on one date.
    
    Attributes:
        patient_id: Patient identifier
        landmark: Date on which the question is asked
        history: Visits before the landmark, oldest first
        label: 1 if the first target diagnosis falls in [landmark, landmark + horizon), else 0
    """
    patient_id: str
    landmark: datetime
    history: List[Visit]
    label: int


def landmark_examples(
    events: Iterable[MedicalEvent],
    target_codes: Collection[str],
    landmarks: Iterable[datetime],
    horizon_days: int,
    data_end: datetime,
    grouper: Optional[VisitGrouper] = None,
    min_visits: int = 1
) -> List[LandmarkExample]:
    """
    Build one example for every patient and landmark at which the question makes sense.
    
    A patient is asked about at a landmark if they have at least `min_visits` visits before it and no
    target diagnosis yet. One patient can appear at several landmarks, so split the examples by
    patient, not by example, when making training and test sets.
    
    Label 0 means that no target diagnosis was recorded within the horizon. This is the right answer
    for patients who are followed until `data_end`. Where patients can leave earlier, as in real
    records, their outcome is unknown and needs survival methods (see ehrsequencing.evaluation).
    The caller also removes patients who died before a landmark, since events do not record deaths.
    
    Args:
        events: Events of one or more patients
        target_codes: Codes that count as the target diagnosis
        landmarks: Dates on which to ask
        horizon_days: Length of the forecast window in days
        data_end: Date until which patients are followed
        grouper: Groups events into visits (default: VisitGrouper(strategy='hybrid'))
        min_visits: Visits required before the landmark
    
    Returns:
        List of LandmarkExample objects, by patient and then by landmark
    
    Raises:
        ValueError: If the horizon after a landmark extends beyond `data_end`. Keeping such landmarks
            would count patients as healthy whose outcome has not been seen yet.
    """
    horizon = timedelta(days=horizon_days)
    landmarks = sorted(landmarks)
    if landmarks and landmarks[-1] + horizon > data_end:
        raise ValueError(
            f"The horizon after landmark {landmarks[-1].date()} ends on "
            f"{(landmarks[-1] + horizon).date()}, after the data end on {data_end.date()}"
        )
    
    grouper = grouper or VisitGrouper(strategy='hybrid')
    events_by_patient = defaultdict(list)
    for event in events:
        events_by_patient[event.patient_id].append(event)
    
    examples = []
    for patient_id, patient_events in events_by_patient.items():
        first_target = min(
            (e.timestamp for e in patient_events if e.code in target_codes), default=None
        )
        for landmark in landmarks:
            if first_target is not None and first_target < landmark:
                break  # already diagnosed, here and at every later landmark
            
            history = grouper.group_events([e for e in patient_events if e.timestamp < landmark])
            if len(history) < min_visits:
                continue
            
            examples.append(LandmarkExample(
                patient_id=patient_id,
                landmark=landmark,
                history=history,
                label=int(first_target is not None and first_target < landmark + horizon)
            ))
    
    return examples
