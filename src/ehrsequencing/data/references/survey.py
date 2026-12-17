"""
Survey-weighted proportions with design-based confidence intervals.

NHANES does not sample people at random. It picks counties, then neighbourhoods, then households, and samples
some groups (older people, some ethnic groups) more heavily than others. Two corrections follow.

**Weights.** Each participant carries an examination weight: the number of people in the US population they
stand for. A prevalence is the weighted share, not the share of participants.

**Clustering.** People from the same sampled area resemble each other, so the sample holds less independent
information than its size suggests. NHANES releases masked design variables, a stratum and a primary sampling
unit (PSU) within it, and the standard error is computed from the variation between PSUs within strata (Taylor
linearization), not between people. Ignoring this makes confidence intervals too narrow.

A subgroup (for example people with diabetes) is estimated as a domain: everyone stays in the design and people
outside the domain contribute zero, so no PSU drops out of the variance calculation.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


def combined_weights(df: pd.DataFrame, cycles: Iterable[int], cycle_col: str = 'cycle',
                     weight_2yr: str = 'WTMEC2YR', weight_4yr: str = 'WTMEC4YR') -> pd.Series:
    """Examination weights for pooling several two-year cycles, following the NCHS analytic guidelines.

    Each two-year weight is divided by the number of cycles pooled. When both 1999–2000 and 2001–2002 are pooled,
    their four-year weight is used instead, counting as two cycles. Rows outside ``cycles`` get weight 0.
    """
    cycles = sorted(set(cycles))
    k = len(cycles)
    weights = pd.Series(0.0, index=df.index)
    in_cycles = df[cycle_col].isin(cycles)
    weights[in_cycles] = df.loc[in_cycles, weight_2yr] / k
    if 1999 in cycles and 2001 in cycles:
        early = df[cycle_col].isin([1999, 2001])
        weights[early] = df.loc[early, weight_4yr] * 2 / k
    return weights.fillna(0.0)


def weighted_proportion(y, weights, strata, psu, domain=None, z: float = 1.96) -> Dict[str, float]:
    """Weighted share of ``y`` (0/1, may be missing) inside ``domain``, with a design-based 95% interval.

    Rows with missing ``y`` are treated as outside the domain (complete-case analysis). The interval is built on
    the logit scale, so it stays inside 0 and 1.

    Returns the estimate, its standard error, the interval, the number of participants and the number of cases.
    """
    y = pd.Series(np.asarray(y, dtype=float))
    w = pd.Series(np.asarray(weights, dtype=float))
    d = pd.Series(True, index=y.index) if domain is None else pd.Series(np.asarray(domain, dtype=bool))
    d = d & y.notna() & (w > 0)
    yv = y.fillna(0.0)

    total = (w * d).sum()
    if total <= 0:
        return {'estimate': np.nan, 'se': np.nan, 'lower': np.nan, 'upper': np.nan, 'n': 0, 'cases': 0}
    p = (w * d * yv).sum() / total

    # Linearized contribution of each person, summed within PSU; variance from PSU totals within strata.
    contribution = w * d * (yv - p) / total
    frame = pd.DataFrame({'stratum': np.asarray(strata), 'psu': np.asarray(psu), 'z': contribution})
    psu_totals = frame.groupby(['stratum', 'psu'])['z'].sum().reset_index()
    variance = 0.0
    for _, group in psu_totals.groupby('stratum'):
        n_h = len(group)
        if n_h < 2:
            continue
        variance += n_h / (n_h - 1) * ((group['z'] - group['z'].mean()) ** 2).sum()
    se = float(np.sqrt(variance))

    if 0 < p < 1 and se > 0:
        logit = np.log(p / (1 - p))
        half = z * se / (p * (1 - p))
        lower, upper = 1 / (1 + np.exp(-(logit - half))), 1 / (1 + np.exp(-(logit + half)))
    else:
        lower = upper = p
    return {'estimate': float(p), 'se': se, 'lower': float(lower), 'upper': float(upper),
            'n': int(d.sum()), 'cases': int((d & (yv == 1)).sum())}
