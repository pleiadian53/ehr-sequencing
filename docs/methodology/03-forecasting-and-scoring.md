# 3 · Forecasting and scoring

"Predict the disease" is not yet a question a model can be tested on. Which patients, knowing what, and how far ahead? This page makes the question exact, and then describes how the answers are scored.

## The question

Every result in this project answers a question of this form:

> A patient has come through visit $L$ without the event. From visits $0$ to $L$ only, what is the chance that the event happens within the next $H$ visits?

It is written $Q(L, H)$. Visits are counted from zero, so $Q(2, 3)$ is asked after a patient's third visit and looks three visits ahead. This is the main question of the current benchmark, and it was chosen before any models were compared.

Visits are used as the clock because that is how the models are built: they read visits and forecast visits. The hierarchical model also receives the gaps in days.

## The forecast

After reading the visits up to $L$, a model gives a **hazard** for each visit ahead. The hazard $h_k$ is the chance that the event happens at the $k$-th coming visit, given that it has not happened before. The chance that the event happens somewhere in the next $H$ visits follows from them:

$$
\mathrm{risk}(L, H) = 1 - \prod_{k=1}^{H} (1 - h_k)
$$

Suppose the next three visits have hazards of 0.10, 0.10 and 0.20. The chance of getting through all three without the event is $0.9 \times 0.9 \times 0.8 = 0.648$, so the risk is about 0.35.

## Patients who leave

Some patients move away, change doctors, or are still well when the study ends. We never learn when the event would have happened. They are called **censored**, and leaving them out would be a mistake, because a patient who was followed for twenty visits without an event tells us a good deal.

With hazards this is easy to handle. Each visit that a patient comes through is one observation of "no event", and it counts towards training up to the day they leave. After that there is simply nothing to learn from. [The survival framework](../methods/discrete_time_survival_analysis/01_survival_framework.md) derives this step by step.

## The scores

A forecast can be good in two ways, and they are measured separately.

**Does it put patients in the right order?** Take one patient who has the event in the window and one who does not. The **AUC** is how often the first was given the higher risk. A coin flip scores 0.5 and a perfect ranking scores 1.

**Are the numbers right?** Among patients who are told 30%, about 30 in 100 should have the event. The **Brier score** measures the distance between forecasts and outcomes, and we report it as a *skill*: 0 means no better than giving every patient the average risk, and 1 is perfect.

Both scores are corrected for patients who leave early, and both are computed on patients the model has never seen. Every benchmark is repeated with several random seeds, so that a difference between two models can be compared with the difference luck makes.

## What to compare with

A score means little by itself, so every benchmark includes two references.

- **A Cox model**, the standard tool in medical statistics. It is given clinical features that summarize the history well: how many chronic conditions, recent acute problems, treatment, age. A sequence model sees only the raw codes and has to discover such summaries by itself.
- **The ceiling.** Our benchmark patients are synthetic, so their true risk is known. An oracle that uses it, including things no model could know, shows how high a score can possibly get.

## Where the models stand

The benchmark uses 20,000 synthetic patients in each of five runs, and asks $Q(2, 3)$:

| | AUC | Brier skill |
|---|---|---|
| LSTM | 0.537 ± 0.012 | 0.003 ± 0.008 |
| Flat BEHRT | 0.547 ± 0.019 | 0.006 ± 0.007 |
| Hierarchical BEHRT | 0.552 ± 0.017 | 0.006 ± 0.005 |
| Cox model with clinical features | 0.553 ± 0.026 | 0.007 ± 0.009 |
| Ceiling (true risk known) | 0.658 ± 0.019 | 0.070 ± 0.016 |

*Mean and standard deviation over five seeds.*

The hierarchical model reaches the level of the Cox model from raw codes alone. The table also says something about the benchmark: in these patients many events come early, and three visits hold only a little information about what follows, even for a model that is handed the right features. Most of the distance to the ceiling seems to come from things that three visits cannot reveal. So this setting cannot tell us yet which way of reading a record is best.

That decides the next step. A benchmark can rank ways of reading a record only if its data holds signal that a record can carry, and the place to find that signal is real records. The next results come from MIMIC-IV, read through the MEDS format, after checks that the data shows known clinical patterns, such as how common each disease is at each age and how much established risk factors raise it. The synthetic patients keep one role that real ones cannot fill: their true risk is known, so they can still say how much of the gap to the ceiling any model could close.

To run the benchmark yourself:

```bash
# a small run on a laptop, a few minutes
python examples/survival_analysis/benchmark_survival.py --data-scale smoke --seeds 0 --epochs 2

# the setting of the table, on a GPU
python examples/survival_analysis/benchmark_survival.py --data-scale pod --seeds 0 1 2 3 4
```
