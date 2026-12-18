# The Data, the Question, and the Three Shapes

**What every method in this folder is given, shown on real records before any model is trained**

Every later page describes one method: its idea, what it can answer, how it is implemented and how it performs. This page describes what all of them share. A method is only as comparable as its input, so all methods here read the same datasets, ask the same questions at the same moments, use the same split of subjects, and are scored by the same metrics. Everything on this page is produced by the harness in [`../harness/`](../harness/), and every record shown can be printed again with [`../describe_data.py`](../describe_data.py).

## One form for every dataset

Datasets arrive in very different layouts. PhysioNet's 2019 challenge publishes one file per ICU stay with one row per hour and forty columns, most of them empty; its 2012 challenge publishes one file per stay with one row per measurement; the kidney simulator writes MEDS. Each is converted once into the same **canonical form**, a single table with one row per observation:

| subject_id | time | code | value |
|---|---|---|---|
| A_p005000 | 2.0 | HR | 71.0 |
| A_p005000 | 2.0 | MAP | 82.0 |
| ckd-0009381 | 11.4 | LAB//LOINC//98979-8 | 120.0 |
| ckd-0009381 | 11.4 | DIAGNOSIS//ICD10CM//I10 | (none) |

`time` is measured from a starting point that makes sense for the dataset, in the dataset's own unit: hours since ICU admission for the two ICU datasets, days since entering the record for the simulator. `code` says what was observed, and `value` holds its number when it has one; a diagnosis code has none. This is the same idea as the MEDS format, with time made relative, which is what a sequence model consumes. Beside the event table sit a table of static facts per subject (age, sex, and so on), a table of outcomes, and a manifest that records where the data came from and its license.

| Dataset | What it records | Subjects | Events | Codes | Time unit |
|---|---|---|---|---|---|
| PhysioNet 2012 | the first 48 hours of ICU stays: vital signs, laboratory values, ventilation; in-hospital death | 12,000 | 5,211,415 | 37 | hours |
| PhysioNet 2019 | hourly vital signs and laboratory values for whole ICU stays; sepsis onset | 40,336 | 10,486,913 | 34 | hours |
| Kidney simulator, 20,000 patients | outpatient visits over years: blood pressure, creatinine and eGFR, urine albumin, HbA1c, diagnoses, prescriptions, dialysis, deaths; and the true state behind the record | 20,000 | 2,029,506 | 27 | days |

Two checks against what the sources publish: 14.2% of the 2012 stays end in death in hospital, as the challenge reports, and 2,932 of the 2019 stays develop sepsis, the challenge's own count.

## The question is asked at a landmark

A prediction is always made at some moment, using only what was known by then. That moment is the **landmark**. An **example** is one subject at one landmark: its input is every event at or before the landmark, and its target comes only from after it. A subject is used at a landmark only if it is still under observation afterwards and has at least one event before it; for an event question, the event must not have happened yet. The same subject can be asked at several landmarks, as a clinician would look at the same chart again a day later.

Three kinds of target cover the questions of the later pages:

- a **label**, a fixed outcome such as death in hospital;
- an **event**, the time from the landmark to the first of one or more competing events, such as kidney failure or death, or to the moment the subject is no longer followed (censoring);
- a **value forecast**, every later observation of one measurement within a horizon, each with its own time, because measurements do not arrive on a schedule.

Five tasks are defined so far, each a short configuration file in [`../configs/tasks/`](../configs/tasks/):

| Task | Dataset | Landmarks | Target | Examples (train / val / test) | What the targets look like |
|---|---|---|---|---|---|
| `p2012_death_at_24h` | 2012 | hour 24 | in-hospital death | 11,969 (8,371 / 1,782 / 1,816) | 14.3% die |
| `p2019_sepsis_onset` | 2019 | hours 12, 24, 48 | sepsis onset within 24 hours | 78,069 (54,555 / 11,912 / 11,602) | 1,701 onsets |
| `p2019_hr_next_6h` | 2019 | hour 24 | every heart rate in the next 6 hours | 29,789 (20,803 / 4,554 / 4,432) | 5.2 values per example |
| `ckd_egfr_next_3y` | simulator | day 730 | every eGFR in the next 3 years | 15,947 (11,251 / 2,275 / 2,421) | 4.8 values per example |
| `ckd_kidney_failure_or_death_5y` | simulator | days 365, 730 | kidney failure or death within 5 years | 36,265 (25,550 / 5,232 / 5,483) | 289 kidney failures, 4,775 deaths |

The last row shows why competing events need their own methods. Among these examples, death comes first sixteen times as often as kidney failure, so a model that treated a death as a patient who simply left the study would badly misjudge the risk of kidney failure.

Subjects are split into training (70%), validation (15%) and test (15%) by a hash of their id, so a subject is in the same split at every landmark, the split is the same in every run, and no subject seen in training is ever scored.

## One record, three shapes

Here is one example from the heart-rate task: stay `A_p005000`, a 77-year-old man in a medical ICU, asked about at hour 24. His record before the landmark has 160 events; the first and last few are:

| time (hours) | code | value |
|---|---|---|
| 2 | HR | 71 |
| 2 | MAP | 82 |
| 2 | O2Sat | 98 |
| 2 | Resp | 20 |
| ... | ... | ... |
| 23 | HR | 81 |
| 23 | SBP | 166 |

The target is the six heart rates recorded in the next six hours: 88, 87, 89.5, 97, 97 and 96 beats per minute, at 1 to 6 hours after the landmark. A method never sees them; it is scored on them.

The same history can be handed to a method in three shapes. They are the shapes described in [What a forecasting model reads](../../longitudinal_measurements/docs/methods/01a_what_a_forecasting_model_reads.md), and the harness builds all three from the same examples.

**Shape 1: the past values of one measurement.** Only the heart rates, as (time, value) pairs with time counted back from the landmark: 20 pairs, from 71 at 22 hours before to 81 at 1 hour before. This is what a mixed-effects model, a Gaussian process or a Kalman smoother reads. It is transparent and cheap, and it ignores everything else in the record.

**Shape 2: one row of summary numbers.** For each frequent code, a fixed set of summaries, the same columns for every example. For his heart rate:

| last | mean | min | max | std | count | slope (per hour) | hours since last |
|---|---|---|---|---|---|---|---|
| 81 | 71.8 | 59 | 91 | 9.5 | 20 | 0.83 | 1 |

With the same eight summaries for each of the 34 codes and his five static facts, the row has 277 features. This is what gradient-boosted trees, a Cox model or a published risk equation reads. Summaries that cannot be computed, such as the mean of a code never measured, stay missing: trees use the fact that a test was not ordered, and other methods must decide how to fill it.

**Shape 3: the ordered list.** All 160 events, each as (time before the landmark, token, standardized value, whether a value exists), followed by his static facts. The last six positions are:

| time before landmark (hours) | token | code | value (standardized) |
|---|---|---|---|
| 1 | 7 | DBP | -0.34 |
| 1 | 2 | HR | -0.22 |
| 1 | 3 | MAP | 0.52 |
| 1 | 4 | O2Sat | -0.07 |
| 1 | 6 | Resp | 0.63 |
| 1 | 5 | SBP | 1.80 |

A token is the code's number in a vocabulary, which a network turns into a learned vector, as a language model does with words. Each value is standardized with its own code's mean and spread, so a systolic pressure of 166 and a heart rate of 81 are on comparable scales: his 166 is 1.8 standard deviations above the average systolic pressure. A batch pads each list to the longest in the batch and carries a mask that marks the real positions. This is what recurrent networks, transformers and continuous-time models read.

The kidney simulator gives the same three shapes over years instead of hours. Patient `ckd-0009381`, a 40-year-old woman, has 22 events in her first two years: five outpatient visits, on days 11, 247, 324, 359 and 417, each with a blood pressure; three of them with a creatinine and an eGFR (120, 117 and 119 mL/min/1.73 m²); hypertension codes; and a prescription from day 324. Then nothing for the 313 days before the landmark. Her target in the next three years is four eGFR values, 121, 120, 120 and 125, at 221, 271, 459 and 1,091 days after the landmark. The density of the two kinds of record differs by two orders of magnitude, which is one of the things the methods pages measure: a method that thrives on 160 events in a day may have little to work with at 3 eGFR values in two years.

## What is learned, and from whom

Three things are estimated from the data before any model is trained, and all three use the training subjects only, so that nothing about validation or test subjects reaches a model through its input:

- the **vocabulary**: codes seen at least a minimum number of times become tokens; rarer codes share one "unknown" token;
- the **value scaling**: the mean and spread of each code's values;
- the **static scaling**: the mean and spread of each static fact, with a flag where it is missing.

## How methods are scored

The same functions score every method, in [`../harness/metrics.py`](../harness/metrics.py).

For a forecast of a value, the **mean absolute error** and **root mean squared error** score a single predicted number. A forecast that is a distribution is scored with the **continuous ranked probability score**. For an observed value $y$ and a forecast with cumulative distribution function $F$, it is

$$
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} \big(F(z) - \mathbf{1}\{z \ge y\}\big)^2 dz ,
$$

where $\mathbf{1}\{z \ge y\}$ is 1 when $z \ge y$ and 0 otherwise, so the integrand measures, at every level $z$, how far the forecast's probability of being below $z$ is from what actually happened. It is in the unit of the measurement, it is lower for a forecast that is both narrow and centered on what happened, and for a single number it equals the absolute error, so point and distribution forecasts are compared on one scale. **Coverage** checks the ranges directly: an 80% range should contain the later value about 80% of the time.

For an event, the **area under the ROC curve** and **average precision** score a yes-or-no outcome, and the **concordance index** scores a time to event with censoring: among pairs of subjects whose order of events is known, the share in which the subject given the higher risk had the earlier event. Calibration of event risks and the errors of counterfactual estimates are added with the pages that need them.

## Scale

The configuration that runs a first pass on a laptop is the same code that runs at full scale. The events of a dataset are held as flat arrays, one for times, codes and values each, with an index of where each subject begins, and they are read from disk on demand, so cutting every subject's history at a landmark is one vectorized search rather than a loop, and a dataset larger than memory still works. Sizes, sequence lengths, batch sizes and devices are configuration, set in a file or on the command line, never constants in the code. Building the 78,069 examples of the sepsis task, with all three shapes available, takes about seven seconds on a laptop.

## Reproducing this page

```bash
python examples/methodology/prepare_data.py physionet_challenge_2019
python examples/methodology/describe_data.py --config examples/methodology/configs/tasks/p2019_hr_next_6h.yaml
python examples/methodology/describe_data.py --config examples/methodology/configs/tasks/ckd_egfr_next_3y.yaml --subject ckd-0009381
```
