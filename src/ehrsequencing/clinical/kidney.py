"""
Kidney function: the equations and categories clinicians use, as plain functions.

Kidney function is reported as the estimated glomerular filtration rate (eGFR): how many millilitres of blood the
kidneys clear per minute, scaled to a standard body surface of 1.73 square metres. It is not measured directly.
Laboratories estimate it from serum creatinine, a waste product muscles release at a steady rate, so the lower
the kidneys' filtering, the higher the creatinine in the blood. Since 2021 US laboratories use the CKD-EPI
equation without a term for race.

The second measure is albuminuria, read as the urine albumin-to-creatinine ratio (UACR, mg of albumin per g of
creatinine). Healthy kidneys let almost no albumin through; a leak is an early sign of damage and the strongest
predictor of decline after eGFR itself.

KDIGO, the international guideline body, stages chronic kidney disease (CKD) on both axes: six eGFR categories
G1 to G5 and three albuminuria categories A1 to A3. A person has CKD when eGFR is below 60 or UACR is 30 or more
(the guideline also requires that this lasts three months, which a single measurement cannot show). The 18
combinations fall into four risk groups, the guideline's colour-coded "heat map", from low to very high risk of
kidney failure and death.

The same functions serve every dataset: NHANES reference figures, simulated patients and, later, real records.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GFR_CATEGORIES = ['G1', 'G2', 'G3a', 'G3b', 'G4', 'G5']
ALBUMINURIA_CATEGORIES = ['A1', 'A2', 'A3']
RISK_GROUPS = ['low', 'moderate', 'high', 'very high']


def egfr_ckd_epi_2021(creatinine_mg_dl, age_years, female) -> np.ndarray:
    """eGFR in mL/min/1.73 m² from serum creatinine by the race-free CKD-EPI 2021 equation.

    eGFR = 142 × min(Scr/κ, 1)^α × max(Scr/κ, 1)^(−1.200) × 0.9938^age × 1.012 (if female),
    with κ = 0.7 and α = −0.241 for women, κ = 0.9 and α = −0.302 for men (Inker et al., NEJM 2021).
    Inputs broadcast like numpy arrays; missing inputs give NaN.
    """
    scr = np.asarray(creatinine_mg_dl, dtype=float)
    age = np.asarray(age_years, dtype=float)
    is_female = np.asarray(female, dtype=bool)
    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (142.0
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age
            * np.where(is_female, 1.012, 1.0))
    return egfr


def gfr_category(egfr) -> pd.Series:
    """KDIGO eGFR category: G1 ≥ 90, G2 60–89, G3a 45–59, G3b 30–44, G4 15–29, G5 < 15."""
    values = pd.Series(np.asarray(egfr, dtype=float))
    return pd.cut(values, bins=[-np.inf, 15, 30, 45, 60, 90, np.inf], right=False,
                  labels=GFR_CATEGORIES[::-1]).cat.reorder_categories(GFR_CATEGORIES, ordered=True)


def albuminuria_category(uacr_mg_g) -> pd.Series:
    """KDIGO albuminuria category: A1 < 30, A2 30–300, A3 > 300 mg/g."""
    values = pd.Series(np.asarray(uacr_mg_g, dtype=float))
    return pd.cut(values, bins=[-np.inf, 30, 300.0000001, np.inf], right=False,
                  labels=ALBUMINURIA_CATEGORIES)


_RISK = {
    ('G1', 'A1'): 'low', ('G2', 'A1'): 'low',
    ('G1', 'A2'): 'moderate', ('G2', 'A2'): 'moderate', ('G3a', 'A1'): 'moderate',
    ('G1', 'A3'): 'high', ('G2', 'A3'): 'high', ('G3a', 'A2'): 'high', ('G3b', 'A1'): 'high',
}


def kdigo_risk_group(gfr_cat, albuminuria_cat) -> pd.Series:
    """The KDIGO heat-map risk group of each (G, A) pair; every pair not listed above is 'very high'."""
    g = pd.Series(gfr_cat).astype(object)
    a = pd.Series(albuminuria_cat).astype(object)
    groups = [
        None if pd.isna(gi) or pd.isna(ai) else _RISK.get((gi, ai), 'very high')
        for gi, ai in zip(g, a)
    ]
    return pd.Series(pd.Categorical(groups, categories=RISK_GROUPS, ordered=True), index=g.index)


def has_ckd(egfr, uacr_mg_g) -> pd.Series:
    """CKD on one measurement: eGFR below 60 or UACR of 30 or more. Missing if either is missing."""
    e = pd.Series(np.asarray(egfr, dtype=float))
    u = pd.Series(np.asarray(uacr_mg_g, dtype=float))
    result = ((e < 60) | (u >= 30)).astype('boolean')
    result[e.isna() | u.isna()] = pd.NA
    return result
