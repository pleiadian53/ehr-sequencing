# What a Forecasting Model Reads

**A companion to [Modeling how a measurement moves, and how treatment moves it](01_longitudinal_modeling_tour.md): the input and output of an eGFR forecast, shown on one patient's record**

The main page opens with a clinician who looks at a patient's chart in year 2 and asks where his kidney function is heading. Before any method can answer, it has to be clear what the method is given and what it hands back. This page makes that concrete on the same simulated patient, `ckd-0000321`, without any code.

## The question, as input and output

A forecasting model answers one question: **given everything known about this patient up to today, what will his eGFR be later?**

The **input** is his history up to the moment of asking, which in the main page's example is two years after he entered the record. The **output** is his eGFR at chosen times after that moment. Nothing recorded after year 2 may enter the input, because in real life it has not happened yet. That moment of asking is called the **landmark**, and the rule that the input stops at the landmark is what keeps a forecast honest.

## What the history is

Picture his chart as a timeline of entries. Each entry says **when** something happened, **what** it was, and sometimes **a number**. Here is his whole record up to the landmark, all 25 entries from his first three visits:

```
year 0.00   outpatient visit
year 0.00   systolic blood pressure      134 mmHg
year 0.00   diagnosis: type 2 diabetes
year 0.00   drug: lisinopril
year 0.00   drug: metformin

year 1.17   outpatient visit
year 1.17   systolic blood pressure      143 mmHg
year 1.17   creatinine                   1.39 mg/dL
year 1.17   eGFR                         63
year 1.17   urine albumin-to-creatinine  338 mg/g
year 1.17   HbA1c                        5.6 %
year 1.17   diagnosis: hypertension
year 1.17   diagnosis: type 2 diabetes
year 1.17   drug: lisinopril
year 1.17   drug: metformin

year 1.56   outpatient visit
year 1.56   systolic blood pressure      131 mmHg
year 1.56   creatinine                   1.33 mg/dL
year 1.56   eGFR                         66
year 1.56   urine albumin-to-creatinine  301 mg/g
year 1.56   HbA1c                        5.4 %
year 1.56   diagnosis: hypertension
year 1.56   diagnosis: chronic kidney disease, stage 2
year 1.56   drug: lisinopril
year 1.56   drug: metformin
------------------------ landmark (year 2): the input ends here ------------------------
```

A few things about this list are worth noticing before any model touches it.

His record has only two eGFR values, and none at entry. The "about 65 at entry" in the main page is his true kidney function, which the simulator knows and no record shows; his first creatinine test came fourteen months after he entered.

The two values point the wrong way. Going from 63 to 66 in five months is a slope of about +7.7 per year, while his true kidney function over the same months fell from about 62 to 61 and went on falling by about 2.3 per year. Two noisy values close together say very little about a slope, which is exactly the problem the mixed-effects model of Rung 1 is built for.

The numbers are a small part of the list. Most entries are codes for diagnoses and drugs that repeat at every visit. The entries that carry kidney information are two eGFR values, two urine albumin values, two HbA1c values and three blood pressures.

The visits are unevenly spaced, fourteen months apart and then five. How a model treats that gap is one of the main differences between the methods.

## Three shapes for the same history

Every method in the main page reads this list. They differ in **how much of it they use, and in what shape they take it in**. There are three common shapes, from the simplest to the richest.

### Shape 1: only the past eGFR values

Keep the eGFR entries and drop everything else:

```
(year 1.17, 63)
(year 1.56, 66)
```

The whole input is a short list of (time, value) pairs. A mixed-effects model fits a line through them, pulls that line toward the average patient's line because two points are weak evidence, and extends it forward to give his eGFR at years 3, 4 and 5. This is Rung 1 in the main page. Its strength is that it is transparent and needs few patients; its weakness is that it ignores the albuminuria, the blood pressure and the drugs, all of which drive how fast kidney function falls.

### Shape 2: one row of summary numbers

Condense the history into a fixed set of columns, the same columns for every patient:

| age | sex | last eGFR | lowest eGFR | eGFR slope so far | last urine albumin | last blood pressure | diabetes | on lisinopril | on SGLT2 inhibitor | visits so far |
|---|---|---|---|---|---|---|---|---|---|---|
| 48 | male | 66 | 63 | +7.7 per year | 301 mg/g | 131 mmHg | yes | yes | no | 3 |

The model reads this one row and returns a prediction. This is Rung 2 in the main page: gradient-boosted trees, or a risk equation such as KFRE. It is simple, fast and often hard to beat. The price is that the order and timing of events are mostly gone. "eGFR 63 and then 66" and "eGFR 66 and then 63" become nearly the same row, unless someone thought to add a column that tells them apart, and every such column is a choice made by hand.

### Shape 3: the whole list, in order

Give the model the timeline itself, entry by entry, each entry as a triple of (time, what, number). The model reads it the way a clinician reads the chart, from the first entry to the last, and it can use the order of events and the gaps between them. This is Rungs 4 and 5 in the main page: recurrent networks, transformers, and continuous-time models such as neural ODEs. It is the richest input and the one that asks the most of the model and of the data.

The "what" part is a code, such as the LOINC code for eGFR or the ICD-10 code for diabetes, and a model learns a vector for each code, much as a language model learns a vector for each word. The "number" part has to be brought in separately, because an eGFR of 66 and an eGFR of 16 share the same code. Two common ways are to cut each lab's range into bins and treat the bin as part of the code ("eGFR between 60 and 70"), or to keep the code's vector and add a learned function of the value. Without either, the model knows that a test was done but not what it showed.

## What comes out

In all three shapes the output is the same kind of thing: his eGFR at chosen times after the landmark. For question 1 of the main page a single number per time would do. Question 2 asks for more: a range, ideally a whole distribution, for example "at year 5, most likely around 55, with an 80% chance of lying between 48 and 62". These numbers only illustrate the form of the answer; they are not the output of a fitted model.

Because eGFR is not measured on a fixed schedule, it is most useful if the model can be asked about *any* time after the landmark, rather than only at, say, exactly 12, 24 and 36 months. Then each test that actually happens later can be compared with what the model said about that date.

## How the model learns

It learns from many patients, each cut at a landmark of their own in the same way: the history before the landmark is the input, and what was recorded after it is the answer. For our patient, the answers in the three years after year 2 are the eGFR values his record later shows: 62, 77, 77, 67, 65, 66 and 69. Across thousands of patients, the model learns which histories tend to lead to which futures. A forecast that comes as a distribution is scored with a proper scoring rule such as CRPS (continuous ranked probability score), which rewards a distribution for being both narrow and centered where the later value fell, and its ranges are checked for coverage: an 80% range should contain the later value about 80% of the time.

Those seven later values all sit above his true kidney function, which fell from about 61 to about 55 over the same three years. This is the slow drift in creatinine production that the main page describes under Figure 1. A model trained on recorded eGFR learns to forecast what the laboratory will report, drift included. In the simulator the true values are known as well, so a forecast can be scored against both, and the difference between the two scores shows how much of a model's apparent skill is skill at predicting the measurement rather than the kidneys.

## What changes for the counterfactual question

Question 3 in the main page asks what his trajectory would look like if the drug started today. For that, one more item goes into the input: **the treatment plan from the landmark onward**, for example "SGLT2 inhibitor from now on" or "no SGLT2 inhibitor at any point". The model is asked for his eGFR under each plan, and the difference between the two answers is the drug's effect for him.

The plan also sharpens what question 1 means. Under usual care, his doctor started the SGLT2 inhibitor at year 4.8, inside the three years after the landmark. "Where is he heading under the care he will actually receive" is therefore a different question from "where is he heading if no new treatment starts". The first is an ordinary forecast. The second is already a counterfactual, because the training data mix patients whose treatment changed partway through with patients whose treatment did not. Saying which of the two a forecast answers decides whether the future treatment is something the model is told or something it has to predict.

The difficulty is that in the training data, doctors chose who received the drug, based on what they saw. A model given "SGLT2 inhibitor: yes" as an input can easily learn *which patients tend to be treated, and how they fare*, rather than *what the drug does*. Rung 6 of the main page is about methods that separate the two.

## Where this project stands

This repository's sequence models already read Shape 3: visits in order, each a set of codes, with the time between visits and the patient's age. They do not yet read the numbers attached to the codes, and their output is the risk of a future diagnosis rather than a future eGFR. Adding the values to the input and a distribution over future eGFR to the output is the first step of the main page's [directions for this project](01_longitudinal_modeling_tour.md#5-directions-for-this-project), and the simulator supplies both the recorded and the true answers to score it against.
