"""
Survival label handling shared by the survival dataset adapters.
"""

from typing import Tuple


def censor_outside_window(
    event_time: int,
    event_indicator: float,
    last_visible_visit: int,
) -> Tuple[int, float]:
    """
    Make survival labels consistent with a truncated visit window.

    If truncation removes the event/censoring visit, the model never sees it, so
    the only valid label is "still event-free at the last visible visit": the
    patient is censored there. Keeping ``event_indicator = 1`` would claim the
    event happened earlier than it did.

    Args:
        event_time:         Visit index of event/censoring in the full history.
        event_indicator:    1 if event, 0 if censored.
        last_visible_visit: Index of the last visit the model can see.

    Returns:
        (event_time, event_indicator) aligned to the visible window.
    """
    if event_time > last_visible_visit:
        return last_visible_visit, 0.0
    return event_time, event_indicator
