# EHR Sequencing

**Reading a medical record as a sequence, to understand how a disease unfolds and what may come next**

📖 **Documentation site:** <https://pleiadian53.github.io/ehr-sequencing/>

Health records are messy. They are kept for care and billing, one entry at a time, so the patient journey, from the first symptoms through diagnosis to treatment, is scattered across tables and never laid out in one place. The same illness can appear under several codes, a test can be repeated many times or never ordered, and months can pass with no entry at all. Yet the early signs of a chronic disease are often in there, spread over years of visits, where they are hard to see in the few minutes a clinician typically has with each patient.

Imagine a patient whose care over ten years leaves about 3,000 entries in a hospital's databases. Blood tests sit in one table, prescriptions in another, diagnoses and procedures in two more. Each entry is a date and a code. `N18.30`, for example, is the ICD-10 code for stage 3 chronic kidney disease, and `33914-3` is the LOINC code for a test of kidney function. Read row by row, the entries say very little. Put back in order, they show the journey: kidney disease was first noted in 2017, it moved to its second stage four years later, and in early 2025 it reached the third.

This project puts records in order and then learns to read them. The entries are grouped into visits, the visits are placed in time, and a model reads the sequence the way a clinician leafs through a chart, from the beginning up to today. Then it is asked what may come next.

![On the left, a cloud of medical codes in four colors: diagnoses, tests, procedures and medications. Threads lead from the codes into a glowing double helix. Each rung of the helix is one of 72 visits over ten years, and the helix descends as kidney function falls through three stages of kidney disease. At the last visit, marked today, it opens into a fan of possible futures.](docs/images/record-to-sequence.svg)

***Figure 1.** One patient's record, sequenced. The codes, the visits with their dates, and the decline in kidney function come from a synthetic patient made with [Synthea](https://github.com/synthetichealth/synthea), so no real person's data is shown. Synthea records diagnoses in SNOMED CT, and the figures show the matching ICD-10 codes. The futures on the right are drawn.*

The name borrows from genomics. A sequencer reads DNA in millions of short fragments, and assembly puts them back together into one ordered string of letters. Every model that interprets genomes today starts from that string. A health record needs the same first step. It even has its own small alphabet, the four kinds of entries that color the rungs in Figure 1: diagnoses, tests, procedures and medications.

The comparison also shows what is special about health records. Letters of DNA sit at even distances, while visits do not. Two weeks between visits and ten months between visits mean different things, and a visit can hold a single code or ninety of them. Records also end for reasons that have nothing to do with the disease, for example when a patient moves away. A method for health records has to handle all of this, and that is what the project is about.

## From rows to a forecast

![Four steps. One: rows of codes from several tables, in no useful order. Two: the codes grouped into visits. Three: seven visits on a time line with 14 to 56 days between them. Four: each visit looks back at earlier ones, and a model forecasts the chance of an event over the next three visits.](docs/images/from-rows-to-forecast.svg)

***Figure 2.** The same patient, between October 2024 and March 2025. The rows, visits and dates are from the record. The bars in step 4 are drawn.*

A query returns the rows in step 1, and nothing in them says which ones belong together. Step 2 collects the codes of each visit and puts them in a fixed order, so that every visit is laid out the same way. The February visit now stands out: kidney function (eGFR) has dropped from 81 to 54, and the third stage of kidney disease is diagnosed on the same day. Step 3 puts the visits on a time line and keeps the gaps between them, because how often a patient comes in is information too.

In step 4 a model reads the visits in order. Each visit may look back at the ones before it and never at the ones after, which is the situation a doctor is in. From the last visit, the model estimates the chance that an event, such as the next disease stage, will have happened by each of the next few visits.

```mermaid
flowchart LR
    R["<b>Record</b><br/>rows of codes"] --> V["<b>Visits</b><br/>grouped and ordered"]
    V --> S["<b>Sequence</b><br/>codes, ages, gaps"]
    S --> E["<b>Encoder</b><br/>reads the past, visit by visit"]
    E --> F["<b>Forecast</b><br/>chance of the event<br/>at each coming visit"]

    style R fill:#f1f0ec,stroke:#8f8e88,stroke-width:2px,color:#000
    style V fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    style S fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    style E fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#000
    style F fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#000
```

Three encoders share this pipeline, from a compact recurrent network to transformers, so they can be compared on the same question. The **[methodology series](docs/methodology/README.md)** follows the patient in Figure 2 through every step.

## What a sequence is for

Chronic diseases unfold over years, and most of what we know about how they unfold is buried in records like this one. Once a record is a sequence, it can answer questions that a table cannot.

![Four panels. Disease progression: stages so far and expected next for kidney disease, COPD and cancer. Survival analysis: two curves of the share of patients still free of an event over five years. Prognostic forecast: one patient's kidney function with a widening range for the next three years. Intervention modeling: the same patient with two futures, treatment unchanged and a new medication started today.](docs/images/what-it-is-for.svg)

***Figure 3.** Four questions for a mature pipeline. These are drawings, except for the gray dots, which are the kidney measurements of the patient in Figure 1.*

**Disease progression.** Chronic kidney disease, COPD and many cancers are described in stages. Two patients at the same stage can be on very different paths, and the order and pace of what came before is what tells them apart. A progression model places a patient on the path and says which stage is likely next.

**Survival analysis.** Often the question is not whether something happens but when: the next hospital stay, the start of dialysis, a relapse. Some patients leave before we find out, and survival analysis is the part of statistics that still learns from them.

**Prognostic forecast.** Here the question is about one person. Given this history, where is this patient likely to be in three years, and how sure can we be? An honest answer is a range that widens with time.

**Intervention modeling.** This is the most useful question and the hardest one. A forecast says what is likely if things go on as they are. A clinician wants to know what would change with a different treatment. Records alone can mislead here, because sicker patients receive more treatment, so a simple model may conclude that the treatment made them sick. The sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab) studies the same question at the scale of a single day in its work on [digital phenotyping](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/README.md), where meals, walks and insulin act on one person's glucose and their order matters.

The **[applications overview](docs/applications/README.md)** takes each of these further, with what is built and what it still needs.

## Where the project stands

The pipeline in Figure 2 runs from end to end, and **survival analysis** is the application in focus. Models are developed on synthetic patients whose true risk is known, because that shows how much of the signal a model has found. The current benchmark asks one question of every model: from a patient's first three visits, what is the chance of the event within the next three? On 20,000 synthetic patients, the best sequence model does as well as a classical Cox model that is handed the right clinical features. The sequence model had to find them in the raw codes by itself. Both are still well below the best score possible, an AUC of 0.55 against 0.66, where 0.5 is a coin flip.

The benchmark also showed where the limit lies: a model can only find the signal its data holds, and simulated records hold little of what makes real ones predictive. The next results therefore come from real hospital records. The pipeline reads MEDS, the format that published EHR models and benchmarks use, so the same code runs on Synthea today and on MIMIC-IV, de-identified records of about 300,000 hospital patients that credentialed researchers can use. Before any model is compared there, checks confirm that the data shows known clinical patterns and that a simple model finds signal in it. [What works today](docs/project/features.md) lists the parts and their state, and [the third methodology page](docs/methodology/03-forecasting-and-scoring.md) has the numbers.

## Get started

```bash
git clone https://github.com/pleiadian53/ehr-sequencing.git
cd ehr-sequencing
mamba env create -f environment-macos.yml    # or environment-cuda.yml, environment-cpu.yml
mamba activate ehrsequencing
pip install -e .
```

The quickest way to see everything work is a small run of the benchmark. It makes 200 synthetic patients, trains the three models for two passes over the data and scores them, so there is nothing to download. With so few patients the scores themselves mean little.

```bash
python examples/survival_analysis/benchmark_survival.py --data-scale smoke --seeds 0 --epochs 2
```

To sequence records of your own, start from a folder of [Synthea](docs/setup/synthea_setup.md) CSV files:

```python
from ehrsequencing.data import SyntheaAdapter, VisitGrouper, PatientSequenceBuilder

# Rows from four tables, as one list of coded events
adapter = SyntheaAdapter("data/synthea/")
patients = adapter.load_patients(limit=100)
events = adapter.load_events(patient_ids=[p.patient_id for p in patients])

# Events into visits, for each patient
grouper = VisitGrouper(strategy="hybrid")
visits = grouper.group_by_patient(events)

# Visits into sequences a model can read
builder = PatientSequenceBuilder(max_visits=50, max_codes_per_visit=100)
vocab = builder.build_vocabulary(visits, min_frequency=5)
dataset = builder.create_dataset(builder.build_sequences(visits, min_visits=2))
```

[INSTALL.md](INSTALL.md) covers each platform in detail.

## Documentation

| Page | What it covers |
|---|---|
| **[Methodology](docs/methodology/README.md)** | How a record becomes a sequence, how models read it, and how forecasts are scored |
| **[Applications](docs/applications/README.md)** | Progression, survival, prognosis and intervention, and what each one needs |
| **[What works today](docs/project/features.md)** | The parts of the toolkit and their state |
| **[Repository layout](docs/project/repository-layout.md)** | Where things live, and where to start reading the code |
| **[Survival analysis, in depth](docs/methods/discrete_time_survival_analysis/README.md)** | A ten-part tutorial, from the survival framework to the hierarchical transformer |
| **[Predicting without seeing the future](docs/methods/causal_survival_analysis/causal-survival-analysis-1.md)** | The most common mistake in modeling health records, and how to avoid it |
| **[Notebooks](notebooks/README.md)** | Exploring Synthea data and training a first survival model |

## Related projects

- **[ssl-lab](https://github.com/pleiadian53/ssl-lab)** develops self-supervised and generative models for biological data, and studies how to predict the effect of an action.
- **[GRL](https://github.com/pleiadian53/GRL)** develops the theory behind those actions, in which a treatment or a meal is a transformation of a person's state.
- **[loinc-predictor](https://github.com/pleiadian53/loinc-predictor)** assigns standard codes to laboratory tests, which is the step before this one when a record's codes are missing or wrong.

## Citation

```bibtex
@software{chiu_ehr_sequencing_2026,
  title  = {EHR Sequencing: Reading Health Records as Sequences},
  author = {Chiu, Barnett},
  year   = {2026},
  url    = {https://github.com/pleiadian53/ehr-sequencing}
}
```

## License

MIT
