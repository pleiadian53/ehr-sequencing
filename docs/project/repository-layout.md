# Repository layout

Reusable code lives in the library under `src/`. The scripts in `examples/` put it to work, one folder for each kind of study, and the tools for renting a GPU are kept apart in `ops/`.

| Directory | What it holds |
|---|---|
| [`src/ehrsequencing/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/src/ehrsequencing) | The library: data, models, synthetic patients, evaluation |
| [`examples/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/examples) | Training and benchmark scripts |
| [`notebooks/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/notebooks) | Interactive tutorials on Synthea data and survival analysis |
| [`docs/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/docs) | The pages of this site |
| [`experiments/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/experiments) | Summaries and plots of finished training runs |
| [`ops/`](https://github.com/pleiadian53/ehr-sequencing/blob/main/ops/README.md) | Running jobs on a rented GPU, never imported by the library |
| [`scripts/data/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/scripts/data) | Data conversion and generation, such as writing a Synthea cohort in the MEDS format or simulating a kidney disease cohort |
| [`scripts/figures/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/scripts/figures) | The programs that draw the figures on this site |
| [`tests/`](https://github.com/pleiadian53/ehr-sequencing/tree/main/tests) | Unit tests |

## The library

```
src/ehrsequencing/
  data/         adapters for data sources (Synthea, MEDS), the visit grouper, the sequence builder,
                forecasting examples cut at a date, and one dataset
                class for each kind of model; references/ reads public
                reference data (NHANES) with survey weights
  clinical/     clinical equations and categories shared by every dataset:
                eGFR (CKD-EPI 2021) and its inverse, the KDIGO kidney
                stages, the Kidney Failure Risk Equation
  models/       LSTM, flat and hierarchical BEHRT, the shared forecast head,
                masked-code pretraining, LoRA, loss functions
  embeddings/   loading code embeddings published by others
  synthetic/    generators of synthetic patients; survival_v2 is the current
                one for coded sequences, ckd/ simulates kidney disease from
                one underlying physiology per patient and keeps the truth
  evaluation/   scores for forecasts, the Cox reference and the ceiling
  benchmarks/   comparing training runs, including models from PyHealth
  training/     a general training loop
  utils/        experiment tracking, memory estimates, sampling, paths
```

## The examples

```
examples/
  survival_analysis/    benchmark_survival.py compares all models on one question;
                        the train_*.py scripts train one model at a time;
                        synthea_landmark_forecast.py is the shortest complete
                        example: Synthea tables in, a scored three-year
                        forecast of heart disease out
  pretrain_finetune/    masked-code pretraining, fine-tuning with LoRA, and
                        experiments on moving a model to a different population
  benchmarking/         comparison with PyHealth models
  data_validity/        reference figures that any dataset must agree with;
                        nhanes_kidney_reference.py computes how common each
                        kidney disease stage is in US adults and how much
                        each stage raises the risk of death;
                        ckd_simulator_check.py compares the kidney disease
                        simulator with those figures and published studies
  ckd_progression/      kidney disease prognosis: kidney failure and death as
                        competing outcomes, then the moves between stages,
                        compared with the Kidney Failure Risk Equation on
                        data that has passed the data_validity checks
```

## Where to start reading

To understand the data side, read [`visit_grouper.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/visit_grouper.py) and then [`sequence_builder.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/data/sequence_builder.py), next to [From codes to a sequence](../methodology/01-from-codes-to-a-sequence.md).

To understand the forecasts, start with [`forecast.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/forecast.py). It is short, and all three models share it. Then follow [`benchmark_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/examples/survival_analysis/benchmark_survival.py), which puts the generator, the models and the scores together.

## Outputs

Scripts write to `output/`, and large data files stay out of the repository in `data/`. Neither folder is tracked, so a clone stays small.
