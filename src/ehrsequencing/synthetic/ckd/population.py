"""
Who enters the simulated cohort: baseline patients drawn from the US population, as NHANES measured it.

A simulator's first promise is that its patients start where real patients start. Instead of inventing joint
distributions of age, kidney function, albuminuria, diabetes and blood pressure, the default population is a
weighted resample of the NHANES 1999–2018 adults built by ``examples/data_validity/nhanes_kidney_reference.py``.
Each simulated patient copies one surveyed person's measurements, drawn with probability proportional to that
person's survey weight, so the cohort at baseline reproduces the US prevalence of every combination of these
measures, including the correlations between them that a parametric model would have to guess.

Two adjustments turn single survey measurements into the simulator's true underlying state:

* Small jitter on the continuous values, so patients copied from the same surveyed person are not identical.
* Shrinkage of urine albumin and eGFR. NHANES measured each once, and one urine sample varies around a
  person's usual level by roughly 40%, one creatinine by roughly 8%. The simulator adds that variation back
  every time it "measures", so the baseline true level must have less spread than the survey's single values,
  or the simulated measurements would spread more than real ones. Each log value is pulled toward the cohort
  mean by the factor sqrt((V − s²) / V), where V is the weighted variance of the survey's log values and s the
  within-person standard deviation, which leaves the variance of one simulated measurement equal to V.

The parametric fallback, :func:`parametric_baseline`, exists for tests and for running without the survey
files; it is not calibrated and is not meant for results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ehrsequencing.data.references.survey import combined_weights

BASELINE_COLUMNS = ['source_id', 'age', 'female', 'race', 'diabetes', 'hba1c', 'sbp', 'egfr', 'uacr']

# NHANES RIDRETH1 codes as the race/ethnicity strings written to the record.
RACE_NAMES = {1: 'hispanic_mexican_american', 2: 'hispanic_other', 3: 'white', 4: 'black', 5: 'other'}

COHORTS = {
    'at_risk': 'adults 40–80 with diabetes, systolic pressure ≥ 140, eGFR < 60 or UACR ≥ 30 '
               '(the people primary care monitors for kidney disease)',
    'adults': 'all adults 40–80',
    'ckd_g3_g4': 'adults 40–80 with eGFR 15–59 (the population the Kidney Failure Risk Equation was built for)',
}

DEFAULT_PARTICIPANTS = Path('output/nhanes_kidney_reference/kidney_participants.parquet')


def cohort_mask(df: pd.DataFrame, cohort: str) -> pd.Series:
    """Which rows of a baseline-like table (age, diabetes, sbp, egfr, uacr) belong to ``cohort``."""
    if cohort not in COHORTS:
        raise ValueError(f"Unknown cohort {cohort!r}; choose one of {sorted(COHORTS)}")
    age_ok = df['age'].between(40, 80)
    if cohort == 'adults':
        return age_ok
    if cohort == 'ckd_g3_g4':
        return age_ok & (df['egfr'] >= 15) & (df['egfr'] < 60)
    diabetes = df['diabetes'].astype('boolean').fillna(False).astype(bool)
    return age_ok & (diabetes | (df['sbp'] >= 140) | (df['egfr'] < 60) | (df['uacr'] >= 30))


def nhanes_baseline(n: int, rng: np.random.Generator, cohort: str = 'at_risk',
                    participants: Optional[pd.DataFrame] = None,
                    participants_path: Optional[Path] = None,
                    within_person_log_uacr_sd: float = 0.35,
                    within_person_log_egfr_sd: float = 0.08) -> pd.DataFrame:
    """Draw ``n`` baseline patients from NHANES adults in ``cohort``, with probability ∝ survey weight.

    Args:
        n: Number of patients.
        rng: Random generator.
        cohort: One of :data:`COHORTS`.
        participants: The participant table written by the NHANES reference script; read from
            ``participants_path`` (default :data:`DEFAULT_PARTICIPANTS`) when not given.
        within_person_log_uacr_sd: Day-to-day standard deviation of log UACR in one person, used to shrink the
            survey's single measurements to underlying levels.
        within_person_log_egfr_sd: The same for log eGFR (biological and analytical variation of creatinine).

    Returns:
        One row per patient with :data:`BASELINE_COLUMNS`; ``source_id`` is ``"<cycle>-<SEQN>"``.
    """
    if participants is None:
        path = Path(participants_path or DEFAULT_PARTICIPANTS)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; run examples/data_validity/nhanes_kidney_reference.py first")
        participants = pd.read_parquet(path)

    df = participants[participants['in_sample']].copy() if 'in_sample' in participants else participants.copy()
    df = df.dropna(subset=['age', 'egfr', 'uacr', 'sbp'])
    df = df[cohort_mask(df, cohort)]
    weights = combined_weights(df, sorted(df['cycle'].unique())).to_numpy()
    if len(df) == 0 or weights.sum() <= 0:
        raise ValueError(f"No NHANES participants with weights in cohort {cohort!r}")
    pick = rng.choice(len(df), size=n, replace=True, p=weights / weights.sum())
    src = df.iloc[pick].reset_index(drop=True)

    def shrunk(column, floor, within_sd):
        """Log values of the picked rows, pulled toward the cohort mean to remove one measurement's error."""
        everyone = np.log(np.maximum(df[column].to_numpy(), floor))
        mean = np.average(everyone, weights=weights)
        var = np.average((everyone - mean) ** 2, weights=weights)
        shrink = np.sqrt(max(var - within_sd ** 2, 0.0) / var)
        return mean + shrink * (np.log(np.maximum(src[column].to_numpy(), floor)) - mean)

    diabetes = src['diabetes'].astype('boolean').fillna(False).to_numpy(dtype=bool)
    hba1c = src['hba1c'].to_numpy(dtype=float)
    hba1c = np.where(np.isnan(hba1c), np.where(diabetes, 7.2, 5.5), hba1c)
    out = pd.DataFrame({
        'source_id': src['cycle'].astype(int).astype(str) + '-' + src['SEQN'].astype(int).astype(str),
        'age': np.clip(src['age'].to_numpy() + rng.uniform(-1.0, 1.0, n), 40.0, 81.0),
        'female': src['female'].to_numpy(dtype=bool),
        'race': src['race_ethnicity'].map(RACE_NAMES).fillna('other').to_numpy(),
        'diabetes': diabetes,
        'hba1c': hba1c,
        'sbp': src['sbp'].to_numpy() + rng.normal(0.0, 3.0, n),
        'egfr': np.clip(np.exp(shrunk('egfr', 1.0, within_person_log_egfr_sd) + rng.normal(0.0, 0.02, n)), 5.0, 160.0),
        'uacr': np.exp(shrunk('uacr', 0.5, within_person_log_uacr_sd) + rng.normal(0.0, 0.05, n)),
    })
    return out[BASELINE_COLUMNS]


def parametric_baseline(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """An uncalibrated stand-in population for tests: plausible ranges, not US prevalence."""
    age = rng.uniform(40, 80, n)
    diabetes = rng.random(n) < 0.3
    egfr = np.clip(rng.normal(105 - 0.8 * (age - 40), 18, n), 8, 150)
    log_uacr = rng.normal(2.2 + 0.8 * diabetes, 1.1, n)
    return pd.DataFrame({
        'source_id': [f'param-{i}' for i in range(n)],
        'age': age,
        'female': rng.random(n) < 0.5,
        'race': rng.choice(list(RACE_NAMES.values()), n),
        'diabetes': diabetes,
        'hba1c': np.where(diabetes, rng.normal(7.4, 1.2, n), rng.normal(5.5, 0.35, n)),
        'sbp': rng.normal(132, 17, n),
        'egfr': egfr,
        'uacr': np.exp(log_uacr),
    })[BASELINE_COLUMNS]
