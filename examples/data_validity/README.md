# Data validity

A model can only learn what its data holds, and a dataset can look like a health record without behaving like one. The scripts here compute reference figures from real populations, the facts any dataset meant to teach a model about a disease should agree with, real or simulated. A dataset that misses them is not used to compare models.

## Kidney disease: `nhanes_kidney_reference.py`

NHANES, the US national health examination survey, measures kidney function in a nationally representative sample every two years, and the National Center for Health Statistics links adult participants to death records. From the ten cycles 1999–2018 (about 48,000 adults with both kidney tests), the script computes:

- how common each stage of chronic kidney disease (CKD) is, on the KDIGO grid of kidney function (eGFR categories G1 to G5) by urine albumin (A1 to A3), and by age, sex and diabetes;
- the hazard of death in each cell of the grid, adjusted for age and sex, over up to 20 years of follow-up;
- what people at each level of risk die of.

All shares use the survey weights, and confidence intervals respect the survey's clustered design. Serum creatinine from 1999–2000 and 2005–2006 is recalibrated as NCHS recommends, and eGFR uses the race-free CKD-EPI 2021 equation laboratories report today.

```bash
python examples/data_validity/nhanes_kidney_reference.py
```

The first run downloads 118 MB of public NHANES files into `$DATA_LAKE_ROOT/epidemiology/nhanes` (default `~/work/data`). The run takes about a minute and writes tables and a summary to `output/nhanes_kidney_reference/`.

What it finds, in brief:

- **How common.** 13.7% of US adults had CKD on one measurement in 2015–2018 (95% interval 12.7–14.8%), consistent with the CDC's published 14%. The share is 6% at ages 20–44 and 34% at 65 and over, and 35% among people with diabetes.
- **How dangerous.** Death rates rise along both axes of the grid. Albuminuria alone, with normal eGFR, doubles the age- and sex-adjusted hazard (2.1); stage G3b with heavy albuminuria multiplies it by 6.5, and G4–G5 with heavy albuminuria by 8.6.
- **What people die of.** Even in the highest risk group, kidney disease is the recorded underlying cause of only about 9% of deaths, against a third from heart disease. Most people with CKD die of something else before their kidneys fail, so a model or simulator of kidney disease has to treat death as a competing outcome.

## A kidney disease simulator, checked against those figures: `ckd_simulator_check.py`

Public records of individual patients over time are hard to obtain, so the project also simulates them, from a model in which every patient has one underlying physiology and the record is only what a health system would observe of it (`ehrsequencing.synthetic.ckd`). Each simulated patient starts as a copy of an NHANES participant, so the cohort at entry has the US mix of age, kidney function, albuminuria, diabetes and blood pressure. From there, month by month, true kidney function falls at a rate set by the patient's own frailty, albuminuria, diabetes, blood sugar, blood pressure and age; hospital stays for acute kidney injury take part of it away for good; ACE inhibitors and SGLT2 inhibitors slow the fall, prescribed when the measured values call for them; dialysis starts near the end; and death competes with all of it.

The record is written the way clinics write it: visits more often for sicker patients, creatinine measured with error and turned into eGFR by the laboratory's equation, urine albumin often not ordered, CKD diagnosis codes only after two abnormal results three months apart and even then often left out, prescriptions, hospital stays with daily creatinine, monthly dialysis sessions, patients who leave the health system, and deaths that do not all reach the record. The truth behind it is kept: every patient's true function each month, every change of stage, the true dates of dialysis and death, and the outcome under another treatment policy (two runs that differ only in a policy share every other random event).

The script checks what the simulation adds over time, which the NHANES baseline does not fix. With 100,000 simulated patients per check:

| Check | Simulated | Reference |
|---|---|---|
| Share with eGFR below 60, survivors now aged 60–69 (entered at 40–59) | 9.3% | 8.4% (NHANES, same ages) |
| Measured eGFR slope per year, CKD without / with diabetes | −1.3 / −2.5 | −1.4 / −2.7 (CRIC) |
| Kidney Failure Risk Equation, C statistic at 2 / 5 years | 0.93 / 0.87 | 0.90 / 0.88 (published) |
| Kidney Failure Risk Equation, predicted / observed 5-year risk | 3.5% / 3.2% | equal when calibrated |
| Death hazard ratio, G3b with moderate albuminuria (A2) | 3.6 | 3.4 (NHANES) |
| Kidney disease as cause of death, very high risk group | 9.6% | 8.9% (NHANES) |
| Emulated SGLT2 inhibitor trial, hazard ratio for the kidney composite | 0.61 (8,418 patients per arm) | 0.61 (DAPA-CKD, 4,304 patients) |

Two figures stay apart. Measured slopes vary less from patient to patient than in CRIC (standard deviation 2.1 and 2.9 against 3.3 and 4.7). And people who reach their seventies in the simulation are healthier than NHANES participants of that age, who belong to older generations.

```bash
python examples/data_validity/ckd_simulator_check.py --n 100000
python scripts/data/simulate_ckd_cohort.py --n-patients 100000 --output-dir output/ckd_sim/at_risk_100k
```

The second command writes a cohort for modelling: the record as a MEDS dataset, read with `ehrsequencing.data.MEDSAdapter` like a real hospital's, and the truth tables beside it. At 100,000 patients both commands need several GB of memory and run on a GPU pod through `ops/run_pipeline.py`; together with the NHANES step they take about 15 minutes there. On a laptop, `--n 20000` gives the same figures within a point or two.
