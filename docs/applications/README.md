# Applications

Once a record is a sequence, it can be asked questions about time: how far a disease has come, when something will happen, where one person is heading, and what a different treatment would change.

![Four panels. Disease progression: stages so far and expected next for kidney disease, COPD and cancer. Survival analysis: two curves of the share of patients still free of an event over five years. Prognostic forecast: one patient's kidney function with a widening range for the next three years. Intervention modeling: the same patient with two futures, treatment unchanged and a new medication started today.](../images/what-it-is-for.svg)

***Figure 1.** Four questions for a mature pipeline. These are drawings, except for the gray dots, which are kidney measurements of the synthetic patient that the [methodology series](../methodology/README.md) follows.*

The four build on each other. Survival analysis asks about one event. Progression asks about a chain of events. A prognostic forecast asks about everything that matters for one person. Intervention modeling asks all of this twice, once for each choice.

| Application | State |
|---|---|
| [Survival analysis](#survival-analysis) | Built and tested on synthetic patients; the current focus |
| [Disease progression](#disease-progression) | Synthetic patients with known stages are ready; a model for stages comes next |
| [Prognostic forecast](#prognostic-forecast) | Works for the chance of an event; forecasting measurements is planned |
| [Intervention modeling](#intervention-modeling) | A research direction, shared with ssl-lab |

## Disease progression

Many chronic diseases are described in stages, and the stages mean something in practice:

- **Chronic kidney disease** has five, defined by how well the kidneys filter the blood. Early stages are often silent. The last one means dialysis or a transplant.
- **COPD**, a lung disease that narrows the airways, has four grades based on how much air a person can breathe out in one second.
- **Cancers** are staged from I to IV by how far they have spread, and they can come back after a quiet period, so the path does not only lead one way.

Two patients at stage 3 can be in very different situations. One may have been stable there for eight years, and the other may have arrived from stage 2 last winter. The stage alone does not show the difference, and the sequence does. A progression model reads the path so far and gives the chance of each next stage over time.

The synthetic patients in this project already carry a true stage for kidney disease, heart failure and COPD at every visit, so a progression model can be checked against the truth. The model itself would extend the survival models from one event to several, with a hazard for every possible move between stages. For cancers, the record would also need tumor staging and treatment cycles, which are often written in reports and not in codes.

## Survival analysis

Survival analysis asks how long it takes until something happens. The name comes from studies of mortality, but the event can be anything with a date: the next hospital stay, the start of dialysis, a relapse.

Its strength is that it learns from patients whose story is not finished. Someone who was followed for three years without a relapse is not a "no". They are a "not in the first three years", and that is worth knowing.

This is the part of the project that is furthest along. Three sequence models give the chance of an event at each of the coming visits, and they are scored against a classical Cox model and a known ceiling. [Forecasting and scoring](../methodology/03-forecasting-and-scoring.md) explains the question and has the results, and the [survival analysis guide](survival_analysis.md) shows how to train the models.

## Prognostic forecast

Survival curves usually describe groups. A patient asks about themselves: given my history, what should I expect?

The survival models already answer part of this, because they read one patient's record and return that patient's chances. The larger goal in Figure 1 is to forecast the course itself, for example kidney function over the next three years, as a range that says how sure the forecast is. Two things are needed. The models have to read measured values and not only codes, and they have to generate possible futures, many of them, so that their spread shows the uncertainty. Generating data that can be trusted like measured data is what the sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab) works on.

A range is only useful if it is right about as often as it says. Of all the forecasts that claim 80% certainty, about 80% should come true, and this has to be checked before anyone relies on one.

## Intervention modeling

A forecast describes what is likely if things go on as they are. A decision needs two forecasts, one for each choice, and the difference between them is the effect of the treatment.

A model trained on records will happily produce both, and they can be badly wrong. Patients who receive a strong medication are often the ones who were doing worst, so in the data the medication goes together with bad outcomes. A model that only learns what goes together will advise against the treatment that helps. This is called **confounding**, and a longer sequence or a larger model does not remove it by itself.

What helps is to be explicit about why patients were treated:

- **Compare like with like.** A rich sequence is an advantage here, because it describes the situation in which the decision was made better than a handful of variables can.
- **Frame the records as a trial.** State who would have been eligible, on which day treatment would have started and what it is compared with, and then build that comparison from the records. This is known as target trial emulation.
- **Say what the records cannot show.** If doctors acted on something that was never written down, no model can correct for it, and the result has to say how much such a gap could change it.

A second idea comes from [ssl-lab](https://github.com/pleiadian53/ssl-lab) and its sibling [GRL](https://github.com/pleiadian53/GRL). There an action is a learned transformation of a person's state: a treatment takes the state before it to the state after it. Several treatments become several transformations applied in order, and the model can be asked what happens if the order changes. The first study, in [digital phenotyping](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/README.md), works on the scale of a day, with meals, walks and insulin acting on glucose. A health record is the same kind of sequence on the scale of years, with medications and procedures as the actions. Carrying the idea over is a long-term aim of this project.

## What this is not

This is research software, developed on synthetic patients. None of its models has been validated for clinical use, and nothing here is medical advice.
