# 1 · From codes to a sequence

A patient in our example has 3,224 coded entries from ten years of care. This page turns them into 72 visits in order.

![Four steps. One: rows of codes from several tables, in no useful order. Two: the codes grouped into visits. Three: seven visits on a time line with 14 to 56 days between them. Four: each visit looks back at earlier ones, and a model forecasts the chance of an event over the next three visits.](../images/from-rows-to-forecast.svg)

***Figure 1.** The example patient between October 2024 and March 2025. The rows, visits and dates are from the record, with the diagnosis shown by its ICD-10 code. The bars in step 4 are drawn. This page covers the first three steps.*

## The rows

Every entry says that something was recorded for a patient on a date. What it was is given by a code, and different tables use different coding systems:

| Table | What it holds | Coding system | Example |
|---|---|---|---|
| Conditions | Diagnoses and findings | ICD-10 in most hospital data, SNOMED CT in Synthea | `N18.30`, chronic kidney disease, stage 3 (`433144002` in SNOMED CT) |
| Observations | Laboratory tests, vital signs, questionnaires | LOINC | `33914-3`, kidney function (eGFR) |
| Procedures | What was done | SNOMED CT | `171207006`, depression screening |
| Medications | What was prescribed | RxNorm | `197604`, digoxin 0.125 mg tablet |

The example patient comes from Synthea, which writes diagnoses in SNOMED CT. The figures translate them into ICD-10-CM, the version used in the United States, because those are the codes most people know. The pipeline itself treats a code as a label and works with either system.

An **adapter** reads the tables and turns every row into the same kind of object, a medical event with a patient, a time, a code, the kind of code and, for tests, a value. Everything after this point works on events, so a new data source needs a new adapter and nothing else. The one included today reads [Synthea](../setup/synthea_setup.md) files.

## Visits

Codes from the same visit belong together. A drop in kidney function and a new diagnosis mean more when they are read side by side, as in the February visit of Figure 1.

Most records carry an encounter number that says which rows belong to the same visit. Where it is missing, entries from the same day are taken as one visit. This is the default, called `hybrid`, and the `VisitGrouper` can also group by encounter only, by day only, or by a time window.

Within a visit the codes have no natural order. A blood test was not "before" a prescription in any useful sense, and the database may return them in any order it likes. So the codes are put in a fixed order by kind: diagnoses, then tests, then procedures, then medications. Every visit is then laid out the same way, and a model does not have to learn that two orders of the same codes mean the same thing.

## Time

The visits of our patient are anything but evenly spaced. Half of the gaps are shorter than 18 days, and the longest is ten months. This is information. Visits bunch together when something is wrong and spread out when things are calm.

For that reason a sequence carries more than the order of its visits:

- **The gap**, the number of days since the visit before.
- **Age** at each visit, since the same finding means different things at 40 and at 75.
- **Position**, whether this is the first visit or the fiftieth.

Which of these a model uses depends on the model, and [the next page](02-reading-a-sequence.md) compares them.

## Numbers a model can work with

The last step replaces each code by a number from a **vocabulary**, the list of all codes that occur often enough to learn from. Rare codes share one entry for "unknown". Patients have different numbers of visits, and visits have different numbers of codes, so shorter ones are padded to a common size and a mask marks which entries are real.

```python
from ehrsequencing.data import SyntheaAdapter, VisitGrouper, PatientSequenceBuilder

adapter = SyntheaAdapter("data/synthea/")
patients = adapter.load_patients(limit=100)
events = adapter.load_events(patient_ids=[p.patient_id for p in patients])

visits = list(VisitGrouper(strategy="hybrid").group_by_patient(events).values())

builder = PatientSequenceBuilder(max_visits=50, max_codes_per_visit=100)
vocab = builder.build_vocabulary(visits, min_frequency=5)
dataset = builder.create_dataset(builder.build_sequences(visits, min_visits=2))
```

The sequence records that kidney function was measured. The adapter also keeps the measured value, 54 in February, and the models do not read it yet. The diagnosis of stage 3 carries part of that information, and reading the values themselves is one of the [next steps](../project/features.md#what-comes-next).

**Next:** [2 · Reading a sequence](02-reading-a-sequence.md)
