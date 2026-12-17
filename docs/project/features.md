# What works today

The toolkit covers the whole way from raw tables to scored forecasts. This page lists its parts, where to find them, and what comes next. The ideas behind them are in the [methodology series](../methodology/README.md).

## Building sequences

| Part | What it does | Code |
|---|---|---|
| **Adapters** | Read a data source and turn its rows into medical events. Synthea's CSV files are supported, and a base class defines what a new source has to provide | [`data/adapters/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/src/ehrsequencing/data/adapters) |
| **MEDS reader and writer** | Reads datasets in MEDS, the Medical Event Data Standard used by published EHR models and benchmarks, for which converters from MIMIC-IV, eICU, OMOP and FHIR exist. Also writes a Synthea cohort as MEDS, so Synthea and real data go through the same code | [`meds.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/adapters/meds.py), [`synthea_to_meds.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/scripts/data/synthea_to_meds.py) |
| **Kidney disease reference figures** | Computes, from NHANES 1999–2018 (the US national health examination survey, about 48,000 adults with kidney tests and up to 20 years of follow-up for death), how common each KDIGO stage of chronic kidney disease is and how much each stage raises the risk of death, with survey weights and design-based intervals. Reproduces the published prevalence (13.7% of adults in 2015–2018, against the CDC's 14%). These are the figures a dataset, real or simulated, must agree with before a model trained on it is believed | [`nhanes_kidney_reference.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/examples/data_validity/nhanes_kidney_reference.py), [`kidney.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/clinical/kidney.py) |
| **Kidney disease simulator** | Simulates patients from one underlying physiology each: true kidney function, albuminuria and blood pressure move month by month, acute kidney injury leaves lasting damage, kidney-protective drugs slow the decline, dialysis and death compete. Patients start as copies of NHANES participants, and the record is written as clinics write it (irregular visits, measurement error, tests not ordered, diagnoses left uncoded, patients lost to follow-up), as a MEDS dataset. The truth is kept for scoring: every change of stage, true dates of dialysis and death, and outcomes under another treatment policy. Checked against NHANES, the CRIC cohort's eGFR slopes, the Kidney Failure Risk Equation and the DAPA-CKD trial | [`synthetic/ckd/`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/synthetic/ckd/simulator.py), [`ckd_simulator_check.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/examples/data_validity/ckd_simulator_check.py), [`simulate_ckd_cohort.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/scripts/data/simulate_ckd_cohort.py) |
| **Visit grouper** | Groups events into visits by encounter, by day, by time window, or by encounter with the day as fallback, and orders the codes of a visit by kind | [`visit_grouper.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/visit_grouper.py) |
| **Sequence builder** | Builds the vocabulary, encodes and pads the visits, and returns a PyTorch dataset | [`sequence_builder.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/sequence_builder.py) |
| **Landmark examples** | Asks about each patient on a given date: the record is cut there, and the answer is whether a first diagnosis follows within a chosen time | [`landmarks.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/landmarks.py) |

## Models

| Part | What it does | Code |
|---|---|---|
| **LSTM** | The compact reference model, with variants for time gaps and for several competing events | [`survival_lstm.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/survival_lstm.py) |
| **Flat BEHRT** | A transformer over all codes of a patient, in three sizes | [`behrt_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/behrt_survival.py) |
| **Hierarchical BEHRT** | Sums up each visit first and then connects the visits | [`hierarchical_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/hierarchical_survival.py) |
| **Forecast head** | Gives the chance of the event at each of the coming visits, shared by the three models | [`forecast.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/forecast.py) |
| **Pretraining** | Fills in hidden codes, or predicts the next visit, to learn from records without labels | [`behrt.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/behrt.py) |
| **LoRA** | Adapts a pretrained model by training a small correction to its weights | [`lora.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/lora.py) |
| **Code embeddings from elsewhere** | Starts from published embeddings such as Med2Vec. See the [guide](../pretrained_embeddings/guide.md) | [`embeddings/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/src/ehrsequencing/embeddings) |

## Synthetic patients

Real health records are private and come with rules about who may see them. Two kinds of synthetic patients make it possible to develop in the open:

- **[Synthea](https://github.com/synthetichealth/synthea)** simulates whole lives with realistic codes in realistic tables. It is used to build and test the data pipeline. The [setup guide](../setup/synthea_setup.md) explains how to generate a cohort.
- **The survival generator** in [`survival_v2.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/synthetic/survival_v2.py) creates patients whose risk at every visit is known. It depends on their chronic conditions, recent acute problems, treatment and age, and the stages of kidney disease, heart failure and COPD are tracked along the way. Because the truth is known, we can tell how much of it a model has found.

## Evaluation

| Part | What it does | Code |
|---|---|---|
| **Worked example** | Goes from Synthea tables to a scored forecast of a first diagnosis of heart disease within three years, next to two simpler models | [`synthea_landmark_forecast.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/examples/survival_analysis/synthea_landmark_forecast.py) |
| **Benchmark** | Trains all models on the same patients and scores them on the same questions, over several seeds | [`benchmark_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/examples/survival_analysis/benchmark_survival.py) |
| **Scores** | Ranking (AUC), accuracy of the chances (Brier score) and calibration, all corrected for patients who leave early | [`landmark_metrics.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/evaluation/landmark_metrics.py) |
| **References** | A Cox model with clinical features, and the ceiling that follows from the true risk | [`landmark_baselines.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/evaluation/landmark_baselines.py) |

## Running on a GPU

Small runs fit on a laptop. For the large benchmark, the [`ops/`](https://github.com/pleiadian53/ehr-sequencing/blob/main/ops/README.md) package rents a cloud GPU, runs one command on it, brings the results back and shuts the machine down.

## What comes next

1. **Real hospital records**, starting with MIMIC-IV, de-identified records of about 300,000 hospital patients, read through the MEDS reader. Before any model is compared, checks confirm that the data shows known clinical patterns, such as how common each disease is at each age and how much established risk factors raise it, and that a simple model finds signal. [The synthetic results](../methodology/03-forecasting-and-scoring.md#where-the-models-stand) show why: a benchmark can only rank models when its data holds signal a record can carry.
2. **Reading values.** Today the models see that kidney function was measured, and not what it was. Laboratory values say a great deal about where a chronic disease is heading.
3. **Disease stages.** Going from a single event to the chain of stages described under [disease progression](../applications/README.md#disease-progression).
4. **Interventions.** Asking what a different treatment would change, with the care that [this question needs](../applications/README.md#intervention-modeling).
