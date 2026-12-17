# CKD progression

A patient with chronic kidney disease (CKD) is seen every few months. Each visit adds a creatinine test, from which the laboratory computes the estimated glomerular filtration rate (eGFR, a measure of how well the kidneys filter blood), and now and then a urine albumin test, a new prescription or a hospital stay. At every new result the clinical question is the same: how likely is this patient to reach kidney failure, meaning dialysis or a transplant, within two or five years, how likely to die of something else first, and through which stages of the disease will they pass on the way.

Nephrologists answer the first part with the Kidney Failure Risk Equation (KFRE), a published formula that uses four numbers from the latest visit: age, sex, eGFR and the urine albumin-to-creatinine ratio. It ranks patients well (a C statistic of about 0.90 at two years in large validations), but it reads only the latest values, it treats death as if the patient had simply left the study, and it says nothing about the stages in between. This project asks whether a model that reads the whole record does better on all three counts.

## The question, as a multi-state model

CKD is graded by eGFR into stages G1 (normal) to G5 (below 15), with G3 split into G3a and G3b, and by urine albumin into A1 to A3. A patient moves down through these stages at their own pace, can start dialysis, and can die at any point. A multi-state model describes exactly that: one rate for each possible move, such as G3b to G4, G4 to dialysis, or any stage to death. From those rates follow the answers a clinician needs, for example the chance of reaching stage 4 within two years, the expected years spent in stage 3, or the chance of dying before dialysis.

The work starts with the competing-risk form, where only the two final outcomes (kidney failure and death) are modeled, because it compares directly with the KFRE. The full multi-state model follows on the same data.

## The data, and the gate it must pass first

Public records that follow individual kidney patients over years are hard to obtain, so the project develops its methods on a kidney disease simulator and moves to real records (MIMIC-IV, read through the MEDS format) when they become available. The simulator gives every patient one underlying physiology, from which the record is written the way a health system writes it: noisy and irregular lab tests, under-ordered urine tests, missing diagnosis codes, prescriptions, hospital stays and incomplete death records. The truth behind the record is kept, including every patient's true kidney function each month and the true date of every move between stages.

No model comparison here counts unless the dataset first passes the kidney checks in [`../data_validity/`](../data_validity/README.md). Those checks compare the data with real populations: how common each stage is and how dangerous (NHANES, the US national health examination survey, linked to death records), how fast eGFR falls (the CRIC cohort study), how well the KFRE ranks and calibrates, what people with CKD die of, and whether an emulated drug trial reproduces the published effect of SGLT2 inhibitors (the DAPA-CKD trial). The simulator passes them at 100,000 patients per check; the figures are in that folder's README.

Results on simulated data are read as "the method recovers a gain of this size when the signal exists", not as clinical findings. Only real records can say whether the signal exists in practice.

## Building blocks

The project uses components that live in the package, because other projects use them too:

| Module | What it provides |
|---|---|
| `ehrsequencing.synthetic.ckd` | The kidney disease simulator: `simulate_ckd_cohort`, its configuration, the record as MEDS and the truth tables |
| `ehrsequencing.clinical.kidney` | The CKD-EPI 2021 eGFR equation and its inverse, KDIGO stages and risk groups, the KFRE |
| `ehrsequencing.data.references.nhanes` | Downloading and reading the NHANES kidney and mortality files |
| `ehrsequencing.data.adapters.meds` | Reading and writing MEDS, so the same code runs on simulated and real records |
| `ehrsequencing.models.survival_lstm` | Discrete-time survival models, including a competing-risks head |

Scripts are developed in this folder first and move into the package once a second script needs them.

## Lines of work

1. **Prognosis with competing outcomes (the main line).** At each new lab, forecast kidney failure and death over two and five years from the whole record, and compare with the KFRE (published and refitted), a Cox model on the clinical variables, and an oracle that knows the simulator's true state, which bounds what any model could reach. Then extend the same model to the moves between stages.
2. **The hidden stage.** In real records the stage is never observed: it is read from noisy tests taken months apart, so a single unusual result can move the apparent stage and a true transition is only known to lie somewhere between two tests. Most studies take the stage of the latest test. This line measures how often that rule is wrong, using the simulator's true stages, and whether smoothing, a hidden Markov model or a sequence model infers the stage better.
3. **A known slope plus a learned correction.** Kidney function usually falls roughly in a straight line with a patient-specific slope, the description nephrologists already use. A hybrid model starts from that line and learns only where it goes wrong (acute injuries, treatment changes, acceleration near the end), and should need less data than a model that learns everything.
4. **Treatment-aware forecasts.** What happens if an SGLT2 inhibitor starts now, compared with not starting? Doctors prescribe when the values call for it, so treated patients are sicker and a naive model can get the effect backwards. The simulator knows each patient's outcome under both choices, and the published trial gives a second check.
5. **Real data.** The main line repeated on MIMIC-IV through MEDS, after the same kidney checks.

## Generating the data

```bash
# Reference figures from NHANES (downloads 118 MB once, about a minute)
python examples/data_validity/nhanes_kidney_reference.py

# The kidney checks (20,000 patients per check runs on a laptop; 100,000 on a GPU pod)
python examples/data_validity/ckd_simulator_check.py --n 20000

# A cohort: the record as MEDS in <output-dir>/meds, the truth in <output-dir>/truth
python scripts/data/simulate_ckd_cohort.py --n-patients 100000 --output-dir output/ckd_sim/at_risk_100k
```

A 100,000-patient cohort needs about 7 GB of memory; on a laptop with 16 GB, generate it on a pod through `ops/run_pipeline.py` (see [`ops/README.md`](../../ops/README.md)).
