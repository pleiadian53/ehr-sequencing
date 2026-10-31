"""
Survival evaluation metrics.

Single source of truth for the C-index used by all survival training and
benchmark scripts. Models turn hazards into one risk score per patient (see each
model's ``compute_risk_score``); this module only ranks those scores.
"""

from typing import Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor, list]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def concordance_index(
    risk_scores: ArrayLike,
    event_times: ArrayLike,
    event_indicators: ArrayLike,
) -> float:
    """
    Harrell's C-index from per-patient risk scores (higher risk = earlier event).

    Matches ``lifelines.utils.concordance_index(event_times, -risk_scores,
    event_indicators)``:

    - A pair (i, j) is comparable if patient i has an event and either
      ``T_i < T_j``, or ``T_i == T_j`` and patient j is censored (censored at the
      same time counts as surviving longer). Two events at the same time are not
      comparable.
    - A comparable pair scores 1 if ``risk_i > risk_j``, 0.5 if the risks tie,
      0 otherwise.

    Args:
        risk_scores:      (N,) - one risk score per patient
        event_times:      (N,) - event or censoring time
        event_indicators: (N,) - 1 if event observed, 0 if censored

    Returns:
        C-index in [0, 1]; 0.5 = random. Returns 0.5 if there are no comparable
        pairs (lifelines raises instead).
    """
    risk = _to_numpy(risk_scores).astype(np.float64).ravel()
    time = _to_numpy(event_times).astype(np.float64).ravel()
    event = _to_numpy(event_indicators).astype(bool).ravel()

    # Rows: index patients i with an event; columns: all patients j.
    r_i, t_i = risk[event, None], time[event, None]
    comparable = (t_i < time[None, :]) | ((t_i == time[None, :]) & ~event[None, :])

    n_pairs = comparable.sum()
    if n_pairs == 0:
        return 0.5
    concordant = (comparable & (r_i > risk[None, :])).sum()
    tied = (comparable & (r_i == risk[None, :])).sum()
    return float((concordant + 0.5 * tied) / n_pairs)
