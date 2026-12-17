# Data validity

A model can only learn what its data holds, and a dataset can look like a health record without behaving like
one. The scripts here compute reference figures from real populations, the facts any dataset meant to teach a
model about a disease should agree with, real or simulated. A dataset that misses them is not used to compare
models.

## Kidney disease: `nhanes_kidney_reference.py`

NHANES, the US national health examination survey, measures kidney function in a nationally representative
sample every two years, and the National Center for Health Statistics links adult participants to death records.
From the ten cycles 1999–2018 (about 48,000 adults with both kidney tests), the script computes:

- how common each stage of chronic kidney disease (CKD) is, on the KDIGO grid of kidney function (eGFR categories
  G1 to G5) by urine albumin (A1 to A3), and by age, sex and diabetes;
- the hazard of death in each cell of the grid, adjusted for age and sex, over up to 20 years of follow-up;
- what people at each level of risk die of.

All shares use the survey weights, and confidence intervals respect the survey's clustered design. Serum
creatinine from 1999–2000 and 2005–2006 is recalibrated as NCHS recommends, and eGFR uses the race-free CKD-EPI
2021 equation laboratories report today.

```bash
python examples/data_validity/nhanes_kidney_reference.py
```

The first run downloads 118 MB of public NHANES files into `$DATA_LAKE_ROOT/epidemiology/nhanes` (default
`~/work/data`). The run takes about a minute and writes tables and a summary to
`output/nhanes_kidney_reference/`.

What it finds, in brief:

- **How common.** 13.7% of US adults had CKD on one measurement in 2015–2018 (95% interval 12.7–14.8%),
  consistent with the CDC's published 14%. The share is 6% at ages 20–44 and 34% at 65 and over, and 35% among
  people with diabetes.
- **How dangerous.** Death rates rise along both axes of the grid. Albuminuria alone, with normal eGFR, doubles
  the age- and sex-adjusted hazard (2.1); stage G3b with heavy albuminuria multiplies it by 6.5, and G4–G5 with
  heavy albuminuria by 8.6.
- **What people die of.** Even in the highest risk group, kidney disease is the recorded underlying cause of
  only about 9% of deaths, against a third from heart disease. Most people with CKD die of something else before
  their kidneys fail, so a model or simulator of kidney disease has to treat death as a competing outcome.
