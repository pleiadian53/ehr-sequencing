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



def creatinine_from_egfr(egfr, age_years, female) -> np.ndarray:
    """Serum creatinine (mg/dL) that the CKD-EPI 2021 equation turns into the given eGFR: its exact inverse.

    A simulator holds kidney function as a filtration rate and has to report it the way a laboratory does, as a
    creatinine value that the laboratory then converts back to eGFR. Writing c = eGFR / (142 × 0.9938^age ×
    1.012 if female), the equation reads c = (Scr/κ)^α when Scr ≤ κ and c = (Scr/κ)^(−1.200) when Scr > κ.
    Both branches are monotone and meet at Scr = κ, where c = 1, so c ≥ 1 gives Scr = κ × c^(1/α) and c < 1
    gives Scr = κ × c^(−1/1.200).
    """
    g = np.asarray(egfr, dtype=float)
    age = np.asarray(age_years, dtype=float)
    is_female = np.asarray(female, dtype=bool)
    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    c = g / (142.0 * 0.9938 ** age * np.where(is_female, 1.012, 1.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        low_creatinine = kappa * c ** (1.0 / alpha)
        high_creatinine = kappa * c ** (-1.0 / 1.200)
    return np.where(c >= 1.0, low_creatinine, high_creatinine)


# Four-variable Kidney Failure Risk Equation (Tangri et al., JAMA 2011; recalibrated for regions in the CKD
# Prognosis Consortium meta-analysis, Tangri et al., JAMA 2016). The JAMA 2016 table gives the hazard ratios
# 0.80 per 10 years of age, 1.28 for men, 0.57 per 5 mL/min/1.73 m² of eGFR and 1.57 per natural-log unit of
# urine ACR in mg/g, whose logarithms are the coefficients below to the rounding of the table. Variables are
# centred at age 70.36, 56.42% men, eGFR 36.11 and ACR e^5.137 ≈ 170 mg/g. The North American baseline survival
# is 0.9750 at 2 years and 0.9240 at 5; the non-North American version lowers the baseline risk by 32.9% and
# 16.5%, which gives 0.9832 and 0.9365 (the values Major et al., PLoS Med 2019, report as published).
KFRE_COEFFICIENTS = {'age_per_10y': -0.2201, 'male': 0.2467, 'egfr_per_5': -0.5567, 'log_acr': 0.4510}
KFRE_MEANS = {'age_per_10y': 7.036, 'male': 0.5642, 'egfr_per_5': 7.222, 'log_acr': 5.137}
KFRE_BASELINE_SURVIVAL = {
    ('north_america', 2): 0.9750, ('north_america', 5): 0.9240,
    ('non_north_america', 2): 0.9832, ('non_north_america', 5): 0.9365,
}


def kfre_risk(age_years, female, egfr, uacr_mg_g, years: int = 5, region: str = 'north_america') -> np.ndarray:
    """Risk of kidney failure treated by dialysis or transplant within 2 or 5 years, by the four-variable KFRE.

    risk = 1 − S0^exp(Σ βk (xk − x̄k)), over age/10, male sex, eGFR/5 and ln(ACR in mg/g). The equation was
    developed and validated for adults with eGFR below 60 (CKD G3–G5); outside that range it is extrapolation.
    """
    if (region, years) not in KFRE_BASELINE_SURVIVAL:
        raise ValueError(f"years must be 2 or 5 and region 'north_america' or 'non_north_america', got {years}, {region}")
    x = {
        'age_per_10y': np.asarray(age_years, dtype=float) / 10.0,
        'male': 1.0 - np.asarray(female, dtype=float),
        'egfr_per_5': np.asarray(egfr, dtype=float) / 5.0,
        'log_acr': np.log(np.maximum(np.asarray(uacr_mg_g, dtype=float), 1e-3)),
    }
    linear = sum(KFRE_COEFFICIENTS[k] * (x[k] - KFRE_MEANS[k]) for k in KFRE_COEFFICIENTS)
    return 1.0 - KFRE_BASELINE_SURVIVAL[(region, years)] ** np.exp(linear)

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
