"""
Multi-horizon hazard forecasts for landmark survival prediction.

A causal encoder gives one representation z_t per visit, built from visits <= t.
The forecast head maps z_t to H hazards for the next H visits:

    h[b, t, k-1] = P(event at visit t+k | no event through visit t+k-1, visits <= t)

so a forecast never uses the codes of the visits it predicts. The probability that
the event happens within the next H visits after landmark t is

    1 - prod_{k=1..H} (1 - h[b, t, k-1])                      (horizon_risk)

Training treats every visit t before the event/censoring time T as a landmark
(``forecast_targets``). Censoring convention: a patient censored at C was observed
event-free through visit C.

The same head, targets, loss and risk are shared by the LSTM, flat BEHRT and
hierarchical BEHRT models, so all three answer exactly the same question.
"""

import torch
import torch.nn as nn


class MultiHorizonHazardHead(nn.Module):
    """
    Map per-visit representations (B, V, d) to H forecast hazards (B, V, H).

    Args:
        input_dim:  Representation size d.
        horizon:    Number of future visits H.
        hidden_dim: Hidden layer size.
        dropout:    Dropout probability.
    """

    def __init__(self, input_dim: int, horizon: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def forecast_targets(
    event_times: torch.Tensor,
    event_indicators: torch.Tensor,
    num_visits: int,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Targets and validity mask for every (landmark t, step k).

    Landmark t is used if the patient is event-free and observed after visit t
    (t < T). Step k targets visit s = t + k:
        s < T                -> 0 (observed event-free at s)
        s == T               -> 1 if event at T, else 0 (censored at T = event-free through T)
        s > T                -> masked (outcome unknown or already happened)

    Args:
        event_times:      (B,) long  - event/censoring visit index T
        event_indicators: (B,) float - 1 if event, 0 if censored
        num_visits:       V, width of the model output
        horizon:          H

    Returns:
        targets: (B, V, H) float
        valid:   (B, V, H) bool
    """
    device = event_times.device
    t = torch.arange(num_visits, device=device).view(1, -1, 1)
    s = t + torch.arange(1, horizon + 1, device=device).view(1, 1, -1)
    T = event_times.view(-1, 1, 1)
    valid = (t < T) & (s <= T)
    targets = ((s == T) & (event_indicators.view(-1, 1, 1) > 0.5)).float()
    return targets, valid


class ForecastHazardLoss(nn.Module):
    """
    Discrete-time negative log-likelihood of the H-step forecasts.

    For one landmark, the observed steps are conditionally independent Bernoulli
    outcomes, so the landmark's loss is the sum of their binary cross-entropies.

    Args:
        weighting: 'landmark' - every eligible landmark counts once (default; with
                                H = 1 this is the standard discrete-time likelihood,
                                so patients at risk longer contribute more);
                   'patient'  - each patient's landmarks share a total weight of 1.
        eps:       Clamp for log stability.
    """

    def __init__(self, weighting: str = 'landmark', eps: float = 1e-7):
        super().__init__()
        if weighting not in ('landmark', 'patient'):
            raise ValueError(f"weighting must be 'landmark' or 'patient', got {weighting!r}")
        self.weighting = weighting
        self.eps = eps

    def forward(
        self,
        forecast_hazards: torch.Tensor,
        event_times: torch.Tensor,
        event_indicators: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            forecast_hazards: (B, V, H)
            event_times:      (B,)
            event_indicators: (B,)

        Returns:
            Scalar loss (0 if the batch has no eligible landmark).
        """
        B, V, H = forecast_hazards.shape
        targets, valid = forecast_targets(event_times, event_indicators, V, H)
        h = forecast_hazards.clamp(self.eps, 1 - self.eps)
        nll = -(targets * torch.log(h) + (1 - targets) * torch.log(1 - h)) * valid.float()

        per_landmark = nll.sum(dim=-1)                     # (B, V)
        is_landmark = valid.any(dim=-1)                    # (B, V): t < T
        n_landmarks = is_landmark.sum(dim=1)               # (B,)
        if n_landmarks.sum() == 0:
            return forecast_hazards.sum() * 0.0

        if self.weighting == 'landmark':
            return per_landmark.sum() / n_landmarks.sum()
        has_any = n_landmarks > 0
        per_patient = per_landmark.sum(dim=1)[has_any] / n_landmarks[has_any]
        return per_patient.mean()


def horizon_risk(forecast_hazards: torch.Tensor, landmark: int, horizon: int) -> torch.Tensor:
    """
    P(event within visits landmark+1 .. landmark+horizon | visits <= landmark).

    Args:
        forecast_hazards: (B, V, H_model) with H_model >= horizon
        landmark:         prediction visit L
        horizon:          H

    Returns:
        (B,) risk
    """
    if horizon > forecast_hazards.shape[-1]:
        raise ValueError(f"horizon {horizon} exceeds the model's {forecast_hazards.shape[-1]}")
    h = forecast_hazards[:, landmark, :horizon]
    return 1.0 - torch.prod(1.0 - h, dim=-1)
