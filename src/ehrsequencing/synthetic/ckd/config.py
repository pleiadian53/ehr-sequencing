"""
Settings of the kidney disease simulator, and the codes it writes into the record.

Every number the simulator uses lives here, grouped by the part of the model it belongs to, with the source or
the reasoning behind its default. Calibration (``examples/data_validity/ckd_simulator_check.py``) compares the
simulated cohort with published figures and moves these defaults; a changed default is a changed simulator, so
the configuration is saved next to every generated dataset.

Units: kidney function in mL/min/1.73 m², urine albumin-to-creatinine ratio (UACR) in mg/g, blood pressure in
mmHg, rates per year unless the name says otherwise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple


@dataclass
class ProgressionParams:
    """How fast kidney function falls.

    The yearly loss of filtration of patient i at time t is

        d_i(t) = base_decline × exp(u_i + β_alb (log UACR_i(t) − log 10) + β_dm diabetes_i
                                    + β_a1c diabetes_i (HbA1c_i − 7) + β_sbp (SBP_i(t) − 130)/10
                                    + β_age (age_i(t) − 60)/10) × treatment and injury multipliers,

    with u_i ~ Normal(0, frailty_sd²) a patient's own tendency to progress, fixed for life. Because d_i depends on
    the current albuminuria and blood pressure, treatments that lower them slow the decline through the same
    path they do in patients. Targets: in the CRIC cohort the observed slope averages −1.4 (SD 3.3) without
    diabetes and −2.7 (SD 4.7) with diabetes; in pooled CKD cohorts about 12% fall faster than 5 per year.
    """
    base_decline: float = 0.40
    frailty_sd: float = 0.95
    beta_albuminuria: float = 0.30
    beta_diabetes: float = 0.50
    beta_hba1c: float = 0.10
    beta_sbp: float = 0.10
    beta_age: float = 0.30
    monthly_noise_sd: float = 0.15           # small random walk on true function, per month
    floor: float = 3.0                       # true function never falls below this
    # Albuminuria: log UACR drifts upward with diabetes and blood pressure and wanders.
    albuminuria_drift: float = 0.02
    albuminuria_drift_diabetes: float = 0.06
    albuminuria_drift_per_10_sbp: float = 0.02
    albuminuria_walk_sd: float = 0.15        # per sqrt(year)
    sbp_drift: float = 0.5                   # mmHg per year
    sbp_walk_sd: float = 2.0                 # mmHg per sqrt(year)


@dataclass
class AKIParams:
    """Acute kidney injury: hospital episodes with a sudden fall in function and incomplete recovery.

    Yearly rate = base_rate × exp(per_10y_age × (age − 60)/10) × diabetes_multiplier^diabetes × (1 + extra
    below 60 + extra below 30). Each episode lowers function by a fraction f ~ Beta(drop_a, drop_b) at its worst,
    keeps a share r ~ Beta(residual_a, residual_b) of that loss for good, and multiplies the later decline rate
    by slope_multiplier: the known path from acute injury to chronic disease.
    """
    base_rate: float = 0.008
    per_10y_age: float = 0.30
    diabetes_multiplier: float = 1.6
    extra_below_60: float = 2.0
    extra_below_30: float = 3.0
    drop_a: float = 2.0
    drop_b: float = 3.0
    residual_a: float = 1.0
    residual_b: float = 4.0
    slope_multiplier: float = 1.15
    min_stay_days: int = 3
    extra_stay_mean_days: float = 2.0
    in_hospital_death: float = 0.08
    coded: float = 0.75                      # share of episodes that get an AKI diagnosis code


@dataclass
class KidneyFailureParams:
    """When kidney failure is treated by dialysis, and who chooses conservative care instead.

    Each patient has a function level, drawn uniformly between the two bounds, at which dialysis would start.
    On reaching it, the patient starts with a probability that falls with age; the others choose conservative
    care, and their death hazard rises steeply.
    """
    start_low: float = 6.0
    start_high: float = 11.0
    start_probability_by_age: Tuple[Tuple[float, float], ...] = ((65, 0.92), (75, 0.80), (85, 0.55), (200, 0.30))


@dataclass
class MortalityParams:
    """Death from any cause.

    Yearly hazard = reference × exp(per_year_age (age − 60)) × female_hr^female × diabetes_hr^diabetes
                    × exp(gfr_log_hr_per_10 × max(0, 60 − eGFR)/10 + alb_log_hr × clip(log UACR − log 10, 0, log 10)
                          + alb_log_hr_above_100 × max(0, log UACR − log 100))
                    × dialysis_hr^dialysis × conservative_hr^(conservative care below 10).

    The reference is a 60-year-old man with healthy kidneys and no diabetes. Targets: the NHANES age- and
    sex-adjusted hazard ratios by KDIGO cell (age 2.35 per 10 years, women 0.68; G3b–A1 1.76, G4–G5–A3 8.6).
    The albuminuria effect is steep up to 100 mg/g and flat above (``alb_log_hr_above_100``): NHANES puts
    moderate albuminuria (A2) at about twice the risk and severe (A3) at only about three times, and severe
    albuminuria already raises death through faster loss of function.
    """
    reference: float = 0.008
    per_year_age: float = 0.085
    female_hr: float = 0.68
    diabetes_hr: float = 1.5
    gfr_log_hr_per_10: float = 0.20
    alb_log_hr: float = 0.35
    alb_log_hr_above_100: float = 0.0
    dialysis_hr: float = 3.0
    conservative_hr: float = 5.0
    # Underlying cause: kidney disease is a minority cause even at very high risk (NHANES: 9%).
    kidney_cause_by_egfr: Tuple[Tuple[float, float], ...] = ((15, 0.20), (30, 0.04), (45, 0.01), (1e9, 0.005))
    cardiovascular_cause: float = 0.33


@dataclass
class TreatmentParams:
    """Kidney-protective drugs: who receives them, and what they do to the underlying state.

    ACE inhibitors or angiotensin receptor blockers lower albuminuria by about a third and systolic pressure by
    about 8 mmHg, and slow the decline. SGLT2 inhibitors cause a small reversible dip in filtration (a few units,
    from lower pressure inside the kidney), lower albuminuria by about 30% and slow the decline; the large trials
    (CREDENCE, DAPA-CKD, EMPA-KIDNEY) report hazard ratios of about 0.6 to 0.7 for their kidney outcomes.
    Prescribing depends on what the clinician has seen, so the data carry confounding by indication.
    """
    acei_alb_factor: float = 0.67
    acei_sbp_mmhg: float = -8.0
    acei_decline_multiplier: float = 0.85
    acei_start_per_visit: float = 0.30
    acei_stop_per_year: float = 0.08
    acei_on_at_entry: float = 0.40           # share already treated at entry among those who qualify
    sglt2_dip: float = 3.0
    sglt2_alb_factor: float = 0.70
    sglt2_decline_multiplier: float = 0.63
    sglt2_glycemic_from: str = '2015-01'     # diabetes use, before kidney approval
    sglt2_glycemic_per_visit: float = 0.02
    sglt2_kidney_from: str = '2020-07'       # kidney indication after DAPA-CKD
    sglt2_kidney_per_visit: float = 0.20
    sglt2_stop_per_year: float = 0.12
    metformin_at_entry: float = 0.65
    metformin_start_per_visit: float = 0.05
    metformin_stop_below_30: float = 0.80
    effect_months: float = 2.0               # time constant for a treatment's effect to set in or wear off
    # Policies for counterfactual runs: 'usual' care, 'never', or 'always' (from entry, never stopped).
    sglt2_policy: str = 'usual'
    acei_policy: str = 'usual'


@dataclass
class CareParams:
    """What the record sees: visits, which tests are ordered, measurement error, coding and censoring.

    Visits per year rise with known risk and with the last measured eGFR (KDIGO suggests testing one to four or
    more times a year by risk). Urine albumin is under-ordered, as it is in practice. A CKD diagnosis code needs
    laboratory evidence first (two low eGFR or two high UACR results at least 90 days apart), and even then many
    clinicians never code early stages.
    """
    base_visits: float = 1.0
    visits_diabetes: float = 1.0
    visits_hypertension: float = 0.5
    visits_below_60: float = 1.0
    visits_below_45: float = 1.0
    visits_below_30: float = 2.0
    visits_below_15: float = 4.0
    engagement_sd: float = 0.4
    creatinine_base: float = 0.45
    creatinine_known_risk: float = 0.35
    creatinine_below_60: float = 0.15
    uacr_diabetes: float = 0.25
    uacr_hypertension: float = 0.10
    uacr_known_ckd: float = 0.35
    hba1c_diabetes: float = 0.60
    hba1c_other: float = 0.08
    creatinine_cv: float = 0.08              # biological + analytical, log scale
    # Creatinine also depends on muscle mass, which changes over years; each patient's creatinine production
    # drifts by a share drawn from Normal(0, sd²) per year, so measured eGFR can rise or fall while true
    # filtration does not (the known gap between eGFR slopes and measured-GFR slopes).
    creatinine_generation_drift_sd: float = 0.02
    uacr_log_sd: float = 0.35                # within-person day-to-day variation, log scale
    hba1c_sd: float = 0.3
    sbp_sd: float = 9.0                      # one clinic reading around the usual level
    never_coder_share: float = 0.40          # clinicians who leave CKD G1–G3 uncoded
    code_probability_mean: float = 0.60
    code_probability_advanced: float = 0.70  # coding at G4–G5, also by never-coders
    diabetes_coded: float = 0.70
    hypertension_coded: float = 0.60
    lost_to_follow_up_per_year: float = 0.04
    death_captured: float = 0.90             # share of deaths that reach the record


@dataclass
class CKDSimulatorConfig:
    """Top-level settings: cohort, calendar, seed and the parameter groups."""
    n_patients: int = 10_000
    cohort: str = 'at_risk'
    seed: int = 0
    enroll_from: str = '2010-01'
    enroll_until: str = '2016-12'            # entry month drawn uniformly between these, inclusive
    end: str = '2024-12'                     # administrative end of follow-up (last month simulated)
    progression: ProgressionParams = field(default_factory=ProgressionParams)
    aki: AKIParams = field(default_factory=AKIParams)
    kidney_failure: KidneyFailureParams = field(default_factory=KidneyFailureParams)
    mortality: MortalityParams = field(default_factory=MortalityParams)
    treatment: TreatmentParams = field(default_factory=TreatmentParams)
    care: CareParams = field(default_factory=CareParams)

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------------------------------------------
# Codes written to the record: (code_type, code_system, code, unit, description). The index is the code id.
# ---------------------------------------------------------------------------------------------------------------
CODES = [
    ('encounter', 'VISIT', 'OUTPATIENT', None, 'Outpatient visit'),
    ('encounter', 'VISIT', 'INPATIENT', None, 'Hospital admission'),
    ('encounter', 'VISIT', 'DIALYSIS', None, 'Dialysis session'),
    ('lab', 'LOINC', '2160-0', 'mg/dL', 'Creatinine [Mass/volume] in Serum or Plasma'),
    ('lab', 'LOINC', '98979-8', 'mL/min/{1.73_m2}',
     'Glomerular filtration rate/1.73 sq M.predicted by Creatinine-based formula (CKD-EPI 2021)'),
    ('lab', 'LOINC', '9318-7', 'mg/g', 'Albumin/Creatinine [Mass Ratio] in Urine'),
    ('lab', 'LOINC', '4548-4', '%', 'Hemoglobin A1c/Hemoglobin.total in Blood'),
    ('vital', 'LOINC', '8480-6', 'mm[Hg]', 'Systolic blood pressure'),
    ('diagnosis', 'ICD10CM', 'N18.1', None, 'Chronic kidney disease, stage 1'),
    ('diagnosis', 'ICD10CM', 'N18.2', None, 'Chronic kidney disease, stage 2 (mild)'),
    ('diagnosis', 'ICD10CM', 'N18.31', None, 'Chronic kidney disease, stage 3a'),
    ('diagnosis', 'ICD10CM', 'N18.32', None, 'Chronic kidney disease, stage 3b'),
    ('diagnosis', 'ICD10CM', 'N18.4', None, 'Chronic kidney disease, stage 4 (severe)'),
    ('diagnosis', 'ICD10CM', 'N18.5', None, 'Chronic kidney disease, stage 5'),
    ('diagnosis', 'ICD10CM', 'N18.6', None, 'End stage renal disease'),
    ('diagnosis', 'ICD10CM', 'E11.9', None, 'Type 2 diabetes mellitus without complications'),
    ('diagnosis', 'ICD10CM', 'E11.22', None, 'Type 2 diabetes mellitus with diabetic chronic kidney disease'),
    ('diagnosis', 'ICD10CM', 'I10', None, 'Essential (primary) hypertension'),
    ('diagnosis', 'ICD10CM', 'N17.9', None, 'Acute kidney failure, unspecified'),
    ('diagnosis', 'ICD10CM', 'Z99.2', None, 'Dependence on renal dialysis'),
    ('medication', 'RXNORM', '29046', None, 'lisinopril'),
    ('medication', 'RXNORM', '52175', None, 'losartan'),
    ('medication', 'RXNORM', '1545653', None, 'empagliflozin'),
    ('medication', 'RXNORM', '1488564', None, 'dapagliflozin'),
    ('medication', 'RXNORM', '6809', None, 'metformin'),
    ('procedure', 'CPT', '90935', None, 'Hemodialysis procedure with single evaluation'),
]
CODE_ID = {code: i for i, (_, _, code, _, _) in enumerate(CODES)}
# CKD stage codes by KDIGO eGFR category index (G1, G2, G3a, G3b, G4, G5) and for dialysis.
CKD_STAGE_CODE_IDS = [CODE_ID[c] for c in ('N18.1', 'N18.2', 'N18.31', 'N18.32', 'N18.4', 'N18.5')]
ESRD_CODE_ID = CODE_ID['N18.6']

# True states for the multi-state truth: KDIGO eGFR categories, then dialysis and death (both absorbing except
# that a dialysis patient can still die).
STATES = ['G1', 'G2', 'G3a', 'G3b', 'G4', 'G5', 'dialysis', 'death']
