# Methods for longitudinal clinical prediction

This folder characterizes the methods available today for predicting from longitudinal clinical data: what each method reads, which questions it can answer and which it cannot, and how it performs when every method is given the same subjects, the same landmark and the same targets. Each method has a tutorial page in [`docs/`](docs/) and an implementation that is configured, not hard-coded, so the configuration that runs on a laptop is the same code that runs at full scale on a GPU.

The data are public datasets that need no credentialing, chosen for the shape of their records rather than for their disease, plus the repository's kidney disease simulator wherever a method needs a truth that no real record contains, such as a patient's outcome under the treatment they did not receive.

## The questions, the methods and their input

The [methods tour](../longitudinal_measurements/docs/methods/01_longitudinal_modeling_tour.md) explains the ladder of methods, and its companion [What a forecasting model reads](../longitudinal_measurements/docs/methods/01a_what_a_forecasting_model_reads.md) explains the three shapes in which a method can take a subject's history: the past (time, value) pairs of one measurement (shape 1), one row of summary numbers (shape 2), or the whole ordered list of (time, code, value) entries (shape 3).

| Question | Methods | Shape | Datasets |
|---|---|---|---|
| Where is a measurement heading, and how sure is that? | mixed-effects models, Gaussian processes, landmark gradient-boosted trees, GRU-D, latent ODEs, neural CDEs, transformers over (time, code, value), state-space models, conformal intervals | 1, 2, 3 | PhysioNet 2019 and 2012, RAND HRS |
| How likely is an event, and when, when several outcomes compete? | Cox and risk equations, Fine–Gray, discrete-time hazard networks, DeepHit, multi-state models, joint models, survival transformers | 2, 3 | PhysioNet 2019 and 2012, SUPPORT2, RAND HRS |
| What is the hidden state behind noisy, irregular measurements? | Kalman smoothing, hidden Markov models, deep Markov models | 1, 3 | kidney simulator (true stages) |
| What will the whole record look like next? | next-event generative transformers, temporal point processes | 3 | EasyTPP benchmarks, Synthea, kidney simulator |
| What would happen under another treatment? | target trial emulation with weighting, g-formula, doubly robust estimators, CRN, Causal Transformer, G-Net, TE-CDE | 2, 3 | kidney simulator (paired policies), tumor-growth simulator |
| Can known physiology anchor a learned model? | mechanistic models with random effects, universal differential equations, neural operators | 1, 3 | kidney simulator, `simglucose`, PDEBench |

## The harness

Every method reads its data through [`harness/`](harness/), so the input each method receives is explicit and every comparison is fair by construction. [The data, the question, and the three shapes](docs/00_the_data_and_three_shapes.md) shows what that input looks like on real records; the questions themselves are configuration files in [`configs/tasks/`](configs/tasks/), and `describe_data.py` prints any task's counts and one example in all three shapes.

| Module | What it does |
|---|---|
| `prepare_data.py` | Downloads a dataset once and converts it to the canonical form |
| `harness/canonical.py` | The canonical form: one sorted event table (subject, time, code, value), a subject table, an outcome table and a manifest |
| `harness/store.py` | The events as flat arrays indexed by subject, memory-mapped from disk, so a subject's history up to any landmark is an index lookup; the vocabulary and value scaling learned from training subjects only |
| `harness/tasks.py` | A question asked at one or more landmarks: a label, a time to one of several competing events, or every later value of a measurement |
| `harness/shapes.py` | The three input shapes, built from the same examples |
| `harness/metrics.py` | Error, CRPS and interval coverage for forecasts; AUROC, average precision and the concordance index for events |
| `harness/config.py`, `harness/training.py` | Configuration from YAML with command-line overrides, and one training loop (mini-batches, gradient accumulation, mixed precision on CUDA, early stopping, checkpoints) |

```bash
# once per dataset; files go to the data lake ($DATA_LAKE_ROOT, else ~/work/data), not the repository
python examples/methodology/prepare_data.py physionet_challenge_2012
python examples/methodology/prepare_data.py physionet_challenge_2019
python examples/methodology/prepare_data.py ckd_sim --source output/ckd_sim/at_risk_20k --name ckd_sim_at_risk_20k

# what a task's examples look like, in the three shapes
python examples/methodology/describe_data.py --config examples/methodology/configs/tasks/p2019_hr_next_6h.yaml

# tests of the harness
python -m pytest examples/methodology/tests -q -o addopts=""
```

| Dataset | Subjects | Events | Codes | Time unit |
|---|---|---|---|---|
| PhysioNet 2012 (first 48 hours in the ICU, in-hospital death) | 12,000 | 5,211,415 | 37 | hours |
| PhysioNet 2019 (hourly ICU data, sepsis onset) | 40,336 | 10,486,913 | 34 | hours |
| Kidney simulator, 20,000 patients (with the true state) | 20,000 | 2,029,506 | 27 | days |

Results on the simulator describe what a method recovers when the signal exists; they are not clinical findings.
