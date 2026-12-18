# Modeling How a Measurement Moves, and How Treatment Moves It

**A guided tour of methods for chronic disease trajectories (eGFR in kidney disease, glucose in diabetes), and what they suggest for this project**

This page is a long tutorial. It starts with one patient and one question a clinician might ask, and then climbs a ladder of methods. Each rung exists because the rung below it fails at something specific, so the story is told as a series of failures and repairs. The last part turns the tour into concrete directions for `ehr-sequencing`.

| Part | What it covers |
|---|---|
| [1. One patient, three questions](#1-one-patient-three-questions) | The worked example that anchors everything else |
| [2. Why this data is hard](#2-why-this-data-is-hard) | Six properties of longitudinal clinical data that every method must face |
| [3. The ladder of methods](#3-the-ladder-of-methods) | Seven families, each motivated by the failure of the one before |
| [4. The landscape on one page](#4-the-landscape-on-one-page) | A table of what each family can and cannot do |
| [5. Directions for this project](#5-directions-for-this-project) | What to build, in what order, and why this repository is unusually well placed |

---

## 1. One patient, three questions

Meet a patient from the project's own kidney disease simulator (`src/ehrsequencing/synthetic/ckd/`). He is 46, has type 2 diabetes, and when he enters the record in 2010 his kidney function is about 65 mL/min/1.73 m². His urine shows a lot of albumin (a ratio of about 340 mg/g, where under 30 is normal), which is a sign that the filters of the kidney are leaking.

A quick reminder of the units. **eGFR** (estimated glomerular filtration rate) says how much blood the kidneys clean per minute, scaled to a standard body size. Healthy young adults sit around 100 to 120. Below 60 for three months counts as chronic kidney disease (CKD), and the stages are cut at 60, 45, 30 and 15. Below 15, a patient usually needs dialysis or a transplant. eGFR is not measured directly: the lab measures **creatinine**, a waste product of muscle, and turns it into eGFR with an equation (CKD-EPI 2021). Creatinine in the blood depends on two things: how fast the kidneys clear it, which is what we want to know, and how fast the muscles make it, which nobody measures. The equation fills in the second from the patient's age and sex, as if everyone of that age and sex made the same amount. That indirection will matter later.

![Line chart over 14 years. Three smooth lines show the patient's true kidney function under three treatment policies, starting together near 65. The orange line (never given an SGLT2 inhibitor) falls to about 10 by year 14. The blue line (SGLT2 inhibitor from entry) starts with a small dip and falls only to about 27. A dashed gray line (usual care, where the drug starts at year 4.8) follows the orange line until then and then drifts between the two. Black dots show the eGFR values in the record; they scatter widely and sit above the dashed line at every test, by about 9 units early on and by about half of the true value near the end.](../../../../docs/images/longitudinal/counterfactual_patient.png)

***Figure 1.** One simulated patient (`ckd-0000321`), run three times through the simulator with the same random draws and three different treatment policies. The lines are his true kidney function, which no record ever shows. The dots are what the record shows under usual care. Made by [`examples/longitudinal_measurements/sglt2_policy_figures.py`](../../sglt2_policy_figures.py).*

Look at Figure 1 slowly, because it holds the whole problem.

- The **dots** are all a model would ever see. Each one is an eGFR lab result, made the way a lab makes it. The simulator takes his true kidney function, works out the creatinine a man of his age would have at that level, adds the day-to-day variation of a single blood test (about 8%), and passes the result through the CKD-EPI equation. The dots are sparse, a few per year. They are noisy, jumping by ten units between nearby visits. And they sit *above* the truth at every one of his 27 tests: by about 9 units (16%) in his first five years, and by about half of his true value in his last few years.
- That last gap is not the equation being applied wrongly. The equation is applied exactly; what fails is its assumption about how much creatinine he makes. In the simulator the assumption fits every patient at entry, and then each patient's own creatinine production drifts away from it at a personal rate. His drift is downward, about 2.4% a year on top of the decline with age that the equation already expects, as a man who slowly loses muscle would. Less creatinine in the blood reads as better filtration, so his eGFR reads high while his kidneys are unchanged, and the gap widens year by year. Real patients drift the same way as they lose or gain muscle, and they can also differ from the assumption from their very first test, through body build, diet or an amputation.
- The **dashed line** is his true path under usual care. His doctor started an SGLT2 inhibitor at year 4.8. You can see the small drop right after it starts: SGLT2 inhibitors lower the pressure inside the kidney's filters, which causes a quick, reversible dip of a few units and then a slower decline. The dip is a known effect of the drug, not damage. The small rise near year 7.7 is the reverse: the drug was stopped for a while, so the dip undid itself and the faster decline returned.
- The **orange and blue lines** are the two futures nobody ever sees together: never treated, and treated from the first day. Because the simulator drew the same random events for both runs (the same infections, the same measurement errors, the same everything), the gap between them is the effect of the drug *for this one person*. By year 14 it is about 18 units. Without the drug he reaches dialysis (the orange line ends there); with it from the start, he is still near 27.

A clinician looking at his chart in year 2 wants three things, and each one is harder than the last:

1. **Forecast.** Where is his kidney function heading over the next three years if nothing changes?
2. **Uncertainty.** How sure is that forecast? A single line is not enough; he needs a range that is right as often as it claims.
3. **Counterfactual.** What would his trajectory look like if we started the drug today instead of in three years?

What a model is actually given to answer these, his record up to year 2 and the three shapes that methods put it in, is laid out entry by entry in the companion page [What a forecasting model reads](01a_what_a_forecasting_model_reads.md).

The rest of this page is about the methods that answer these three questions, in the order the field developed them. Each is a response to something the previous one could not do.

---

## 2. Why this data is hard

Before the methods, a short list of what any method has to cope with. Each item is visible in Figure 1, and each one will come back as the reason a method exists.

**(a) Irregular timing.** Visits are not evenly spaced. Two weeks and ten months between eGFR values mean very different things, and the gap itself carries information: doctors see sicker patients more often. In the simulator, visit frequency rises as the last measured eGFR falls, exactly as KDIGO guidelines suggest.

**(b) Noise and bias in measurement.** A single creatinine value varies by roughly 5 to 10% from day to day for biological and lab reasons. On top of that, eGFR is an *estimate*: the equation assumes how much creatinine a person of a given age and sex makes, so anyone whose muscles make more or less than that gets a biased value. The bias is not fixed. It moves as the person's muscle mass changes, which is the slow divergence between the dots and the line in Figure 1. A model that treats eGFR as kidney function plus random noise will read such a drift as a change in the kidneys.

**(c) Informative missingness.** Which tests are ordered depends on what the doctor already believes. Urine albumin is under-ordered in practice; HbA1c is ordered mostly for people known to have diabetes. A missing value is therefore not random, and a model that fills it in as if it were will be misled.

**(d) Informative dropout and competing events.** Patients leave the record when they start dialysis, die, or move away. Dialysis and death happen mostly to patients whose kidney function fell fast. If a model only learns from patients who stay, it sees a world where kidney function falls more slowly than it really does.

**(e) Confounding by indication.** Treatments are given because of what the doctor sees. Sicker patients get more drugs, so in raw data, drugs go together with bad outcomes, even helpful drugs.

**(f) Treatments act on the state, with their own time course.** An SGLT2 inhibitor causes a dip in the first weeks and then a slower slope over years. An ACE inhibitor lowers albuminuria and blood pressure, which then slows the decline. The effect of a drug is not a single number: it is a change in the *dynamics*.

Keep these six letters in mind. The methods below are best understood as different choices about which of them to handle, and how.

---

## 3. The ladder of methods

```mermaid
flowchart TB
    A["<b>Rung 1</b> · Mixed-effects slope models<br/>(each patient has a line; lines borrow strength)"]
    B["<b>Rung 2</b> · Landmark prediction with tabular ML<br/>(GBDT on engineered features, KFRE)"]
    C["<b>Rung 3</b> · Joint longitudinal–survival models<br/>(the measurement and the dropout, together)"]
    D["<b>Rung 4</b> · Continuous-time deep sequence models<br/>(GRU-D, latent ODEs, neural CDEs, time-aware transformers)"]
    E["<b>Rung 5</b> · Generative foundation models of the record<br/>(Delphi-2M, CoMET, ETHOS, MOTOR)"]
    F["<b>Rung 6</b> · Counterfactual trajectory models<br/>(g-methods, CRN, Causal Transformer, TE-CDE)"]
    G["<b>Rung 7</b> · Mechanistic–neural hybrids, 'digital twins'<br/>(known physiology + learned parts)"]
    A --> B --> C --> D --> E --> F --> G

    style A fill:#f1f0ec,stroke:#8f8e88,color:#000
    style B fill:#f1f0ec,stroke:#8f8e88,color:#000
    style C fill:#e3f2fd,stroke:#1976d2,color:#000
    style D fill:#e3f2fd,stroke:#1976d2,color:#000
    style E fill:#eef2ff,stroke:#6366f1,color:#000
    style F fill:#fef3c7,stroke:#b45309,color:#000
    style G fill:#fef3c7,stroke:#b45309,color:#000
```

The order is not strictly historical, and the rungs are not ranked by quality. A higher rung handles more of the six difficulties, but it also needs more data, more assumptions, or both. In practice the lower rungs are the baselines a higher rung must beat, and they often win.

### Rung 1. Mixed-effects slope models: every patient has a line

**The worked example first.** Suppose our patient has three eGFR values in his first two years, at times $t = 0, 1, 2$ years, and a straight line through them falls by 8 units per year. Is that his true rate of decline? Probably not. Three noisy points over two years are not much evidence, and across all patients like his the average decline is closer to 2 per year. A sensible estimate should land somewhere between "his own data say −8" and "people like his average −2". The question is where. That "somewhere in between" is the core idea of a mixed-effects model.

**The model.** The linear mixed-effects model (LMM) for eGFR is

$$
\text{eGFR}_{ij} = \underbrace{(\beta_0 + b_{0i})}_{\text{his starting level}} + \underbrace{(\beta_1 + b_{1i})}_{\text{his slope}} t_{ij} + \varepsilon_{ij}.
$$

Every symbol, in words:

- $i$ indexes patients and $j$ indexes that patient's measurements, so $\text{eGFR}_{ij}$ is patient $i$'s $j$-th value and $t_{ij}$ is when it was taken (in years since entry).
- $\beta_0$ and $\beta_1$ are the **fixed effects**: the average starting level and the average slope in the population. They can depend on covariates, for example $\beta_1$ can be steeper for patients with diabetes.
- $b_{0i}$ and $b_{1i}$ are the **random effects**: how far patient $i$'s own level and slope sit from the average. They are assumed to come from a normal distribution with mean zero, and the spread of slopes is $\tau^2 = \mathrm{Var}(b_{1i})$.
- $\varepsilon_{ij}$ is measurement noise, with variance $\sigma^2$.

So the model says: each patient has their own straight line, the lines vary around a population line, and each measurement is that patient's line plus noise.

**Where the "in between" comes from.** The model's best guess of his slope (the best linear unbiased predictor, or BLUP) pulls his own estimate toward the average. For intuition, ignore the intercept and suppose we only estimate the slope. Then

$$
\hat{b}_{1i} = \underbrace{\frac{\tau^2}{\tau^2 + \sigma^2 / S_{tt}}}_{\text{shrinkage weight } w} \times (\text{his own slope} - \beta_1),
\qquad S_{tt} = \sum_j (t_{ij} - \bar t_i)^2 .
$$

In words: the weight $w$ is the share of the variation in his raw slope that is real person-to-person variation ($\tau^2$) rather than noise ($\sigma^2/S_{tt}$, the sampling variance of a slope fitted to his points). $S_{tt}$ measures how spread out his visits are in time: more spread, more information about the slope, less noise.

Now plug in plausible numbers: population slope $\beta_1 = -2$ per year, spread of true slopes $\tau = 3$ (so $\tau^2 = 9$), measurement noise $\sigma = 6$ (so $\sigma^2 = 36$), and visits at 0, 1 and 2 years, which gives $S_{tt} = 1 + 0 + 1 = 2$. Then $\sigma^2/S_{tt} = 18$, and

$$
w = \frac{9}{9 + 18} = \frac{1}{3}, \qquad \text{estimated slope} = -2 + \tfrac{1}{3}(-8 - (-2)) = -4 .
$$

His estimate moves only a third of the way from the population average toward his own data. If he had ten years of visits, $S_{tt}$ would be large, $w$ would approach 1, and the model would trust his own line.

**Why this rung matters.** It is the clinical and regulatory standard. A 2018 workshop of the National Kidney Foundation with the FDA and EMA concluded that the change in eGFR slope can serve as a surrogate endpoint for kidney trials, because a treatment difference of roughly 0.5 to 1.0 per year in slope predicts a lower risk of later kidney failure (see the meta-analyses by Inker and colleagues, for example [Nature Medicine 2023](https://www.nature.com/articles/s41591-023-02418-0)). Trials of SGLT2 inhibitors report two slopes: an **acute slope** over the first weeks, which captures the dip, and a **chronic slope** afterwards, which captures the protection. That is a piecewise-linear mixed model, and it is the simplest model that respects difficulty (f).

**Where it fails.** It assumes straight lines, so it cannot represent acceleration. It treats the timing of visits as fixed, ignoring (a) and (c). It ignores dropout (d), which biases the slope. And it is a description, not a causal model, so it cannot answer the counterfactual question unless the data come from a randomized trial.

### Rung 2. Landmark prediction with tabular machine learning

**Recap.** Rung 1 describes each patient's path with a few numbers. Rung 2 drops the attempt to describe the path and asks a narrower question.

**The worked example.** At year 2 (the *landmark*), we freeze our patient's history and compute a row of features: his last eGFR, his mean and minimum over the past year, the slope of the last few values, his latest albuminuria, HbA1c, blood pressure, age, the drugs he is on, and his diagnoses. Then we ask a yes-or-no question about the future, for example "will his eGFR fall by 30% or more within three years?", or "will his slope be steeper than −5 per year?". A gradient-boosted tree model (XGBoost, LightGBM, CatBoost) learns the answer from thousands of such rows.

**Why it is popular.** It is hard to beat on tabular data, it tolerates missing values, it trains in minutes, and the features are easy to explain to clinicians. Much of what is deployed in hospitals looks like this. Its classical cousin is the **Kidney Failure Risk Equation** (KFRE), a Cox model with four inputs (age, sex, eGFR, albuminuria) that predicts kidney failure at two and five years. The repository already implements KFRE in `clinical/kidney.py`, and its landmark machinery (`data/landmarks.py`) is exactly what this rung needs.

**Where it fails.** The features throw away the timing and order of events, which is the thing this project was built to keep. The output is a probability of one event, not a trajectory, so questions 1 and 2 are only partly answered. And a model that includes "is on an SGLT2 inhibitor" as a feature learns how treated patients fare, not what the drug does. Setting that feature to 1 for an untreated patient does not produce a counterfactual. Rung 6 shows how wrong that can be.

### Rung 3. Joint models: the measurement and the dropout, together

**Recap.** Rungs 1 and 2 both ignore difficulty (d): patients leave the record for reasons tied to the very measurement we are modeling.

**The worked example.** Imagine 100 patients whose true eGFR falls 4 per year on average, but the fastest decliners reach 15 and start dialysis within five years, after which their eGFR values are no longer part of the CKD record. If we fit a slope only to the values we see in years 3 to 5, we are looking mostly at the slow decliners who are still there. The fitted average slope will look flatter than 4. The patients who would have pulled it down are gone, and they are gone *because* they declined fast.

**The model.** A joint model ties two sub-models together. The first is a mixed model like Rung 1 for the true, noise-free trajectory, which we call $m_i(t)$. The second is a survival model for the time to the event that ends observation:

$$
h_i(t) = h_0(t) \exp\big(\gamma^\top w_i + \alpha m_i(t)\big).
$$

In words: $h_i(t)$ is patient $i$'s **hazard**, the instantaneous risk of the event at time $t$ given that it has not happened yet. $h_0(t)$ is a baseline hazard shared by everyone. $w_i$ are baseline covariates with coefficients $\gamma$. The key term is $\alpha m_i(t)$: the hazard depends on the *current true value* of the trajectory. If $\alpha$ is negative, lower kidney function means higher risk of dialysis. Because the two parts share $m_i(t)$, fitting them together lets the dropout inform the trajectory and the trajectory inform the dropout. Patients who left early are no longer silently ignored; their leaving is evidence that their trajectory was steep.

When there are several ways to leave (dialysis, death from other causes), the survival part becomes a **competing-risks** model, with one hazard per cause. Machine-learning versions of the survival part include Random Survival Forests, DeepSurv (a neural Cox model), and DeepHit (a discrete-time network for competing risks). This project's survival models are discrete-time hazard models of exactly this family, so this rung connects directly to what is already built.

**Where it fails.** Classical joint models (the R packages `JM`, `JMbayes2`) assume simple parametric trajectories and become slow with many patients or many measurements. And they are still associational: they model what happens under the treatment patterns in the data.

### Rung 4. Continuous-time deep sequence models

**Recap.** So far, trajectories were straight lines or simple curves, and time between visits was just a number fed into a formula. Rung 4 lets a neural network learn the dynamics, and makes the gaps between observations part of the model's structure. This is the answer to difficulty (a).

**The worked example.** Two patients have the same two eGFR values, 55 and 50. For one of them the values are two weeks apart; for the other, ten months. A standard recurrent network that reads values as a list cannot tell them apart unless we feed it the gap as an extra input and hope it learns what to do with it. A continuous-time model instead *evolves its internal state through the gap*: for two weeks, almost nothing changes and the drop from 55 to 50 looks like noise; for ten months, the state has drifted a long way and the drop looks like real decline.

**The ideas, from simplest to most expressive.**

1. **Time-decay recurrent networks (GRU-D, 2018).** A GRU whose hidden state and whose memory of the last observed values decay toward a learned default as time passes. A value seen long ago is trusted less. Simple and effective.
2. **Neural ODEs and the ODE-RNN / latent ODE (2018–2019).** The hidden state $z(t)$ follows a differential equation whose right-hand side is a neural network:
   $$
   \frac{dz(t)}{dt} = f_\theta\big(z(t), t\big).
   $$
   In words: $f_\theta$ (a small network with weights $\theta$) says, for the current state, in which direction and how fast the state moves. Between observations, the state is carried forward by solving this equation for exactly as long as the gap lasts. At an observation, a recurrent update folds in the new value. The latent ODE version is a variational autoencoder: an encoder reads the history into a distribution over the starting state, and sampling from it gives a *set* of possible futures, which addresses question 2.
3. **Neural controlled differential equations (neural CDEs, 2020).** Here the data drive the dynamics continuously:
   $$
   dz(t) = f_\theta\big(z(t)\big) dX(t).
   $$
   $X(t)$ is a smooth path drawn through the observed data (values, plus time and an indicator of which values were observed). In words: the state changes in proportion to how much the data path changes. Long quiet gaps produce little change; a sudden jump in eGFR produces a big one. Missingness indicators can be channels of $X$, which addresses difficulty (c).
4. **Time-aware attention and state-space models.** Transformers with continuous-time encodings (for example mTAN, or the age and time-gap embeddings this project's BEHRT models already use) and structured state-space models (S4, Mamba). These scale better than ODE solvers to long records.

**Where it fails.** These models forecast well and can produce honest uncertainty, but they still learn the treatment patterns of the data. They answer questions 1 and 2, not question 3.

### Rung 5. Generative foundation models of the whole record

**Recap.** Rung 4 models a handful of measurements. Rung 5 models *everything in the record*, codes and values alike, as one long sequence of tokens, and learns to generate it. This is the rung closest to where `ehr-sequencing` started.

**The idea.** Train a transformer to predict the next event in a patient's record, including what it is and when it happens. Once trained, the model can generate a patient's future by sampling one event after another, many times, and those samples are a distribution over possible futures. Numeric values are usually turned into tokens by binning, for example "eGFR in the 40–45 bin". Recent examples:

- **Delphi-2M** ([Nature, 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12589094/)), a modified GPT trained on UK Biobank and validated on Danish registries, which generates the timing and identity of over 1,000 diseases decades ahead.
- **CoMET** ([2025](https://arxiv.org/abs/2508.12104)), from Epic and Microsoft, trained on billions of encounters from Epic Cosmos. It reports that forecasting quality improves with scale, as with language models.
- **ETHOS**, **MOTOR** (a foundation model specifically for time-to-event outcomes) and **CLMBR**, open research models of the same family; MOTOR and CLMBR come with code in the FEMR/MEDS ecosystem that this project already reads.

**Where it fails, and why it matters here.** It is tempting to ask such a model a counterfactual question by inserting a "start SGLT2 inhibitor" token into the prompt and sampling. But the model has learned *which patients get that token, and what happens to them*, which is a different thing from *what the drug does*. Every confounding problem of Rung 2 is still there, now inside a much larger model. Scale makes the forecasts better; it does not make them causal.

### Rung 6. Counterfactual trajectory models

**Recap.** Rungs 1 to 5 get better and better at question 1 and 2, and all of them fail at question 3 for the same reason: confounding. This rung confronts it directly. It is also where the worked example becomes uncomfortable, so let us start there.

#### The worked example: an apparent benefit that the drug did not cause

Using the same simulator, the companion script runs 400 diabetic patients with moderately reduced kidney function under three policies: usual care, everyone on an SGLT2 inhibitor from entry, and nobody on one. Among the 339 patients who survive the first four years in all three runs, we compare the patients who were *ever* prescribed the drug under usual care with those who never were, using their true change in kidney function over the first four years.

![Bar chart. Left group, "What the record shows (usual care)": ever-prescribed patients decline 2.0 per year, never-prescribed 4.0 per year. Right group, "Same two groups if nobody got the drug": the same values, 2.0 and 4.0. Title: the 2-unit benefit is there even without the drug; the true average effect is +0.77 per year.](../../../../docs/images/longitudinal/selection_bias.png)

***Figure 2.** The naive comparison suggests the drug slows decline by 2 units per year. Running the same patients with no drug at all gives the same 2-unit gap, so it was never the drug. The true average effect of starting at entry, read off the paired simulator runs, is 0.77 per year.*

The left pair of bars is what any analysis of the record would see: patients who were ever prescribed the drug declined at 2.0 per year, the others at 4.0. That reads like a strong benefit. The right pair runs the *same patients* through a world where nobody was ever prescribed the drug, and the gap is still 2.0. The drug did not create the gap. The people who were prescribed it were different.

Why? Under usual care in this simulator, kidney-protective SGLT2 use starts after its approval for kidney disease in mid-2020, so the median patient who ever got it started six and a half years after entry. To be prescribed it at all, a patient had to *survive and stay in the record* that long. The patients who did were younger and had a lower personal tendency to progress (the simulator's "frailty"). Defining a group by something that happens later in follow-up ("ever treated") selects on surviving to that point. This is called **immortal-time bias**, a cousin of the look-ahead leakage described in [Predicting without seeing the future](../../../../docs/methods/causal_survival_analysis/causal-survival-analysis-1.md).

Here the bias made the drug look *better* than it is. In other settings, confounding by indication (sicker patients get treated) makes a helpful drug look *harmful*. Either way, the size and even the sign of a naive estimate cannot be trusted. Note also that the true effect of 0.77 per year is an average: it is larger for patients who would progress fast and smaller for slow progressors. A good counterfactual model should recover that variation, not just the average.

#### The formal setup

To make the question precise, use **potential outcomes**. Let $\bar a = (a_1, a_2, \dots, a_K)$ be a treatment *sequence*, for example "on SGLT2 inhibitor in every month from now". Then $Y_t(\bar a)$ is the eGFR the patient *would* have at time $t$ if he followed that sequence. Only one sequence is ever followed, so for each patient we see at most one of these potential outcomes. A counterfactual trajectory model estimates

$$
\mathbb{E}\big[ Y_{t+\tau}(\bar a) \big| \bar H_t \big],
$$

in words: the expected eGFR $\tau$ months from now, under a chosen future treatment sequence $\bar a$, given everything recorded up to now ($\bar H_t$, the history).

Three assumptions make this estimable from records:

- **Consistency.** If he actually followed $\bar a$, his observed outcome equals $Y(\bar a)$. (The treatment is well defined.)
- **Sequential exchangeability (no unmeasured confounding).** At each time, the decision to treat depends only on things recorded in the history. If doctors acted on something never written down, this fails.
- **Positivity.** For every kind of patient, each treatment choice had some chance of happening. If nobody with eGFR below 20 is ever started on the drug, the data cannot say what would happen if they were.

#### Why ordinary adjustment breaks over time

With a single treatment decision, we would "adjust for" baseline eGFR by including it in a regression. Over time, that breaks. eGFR at month 12 is a **confounder** of the month-12 treatment decision (low eGFR makes the doctor start the drug) and also a **mediator** of the month-0 treatment (the drug started at month 0 changed the eGFR seen at month 12). Adjusting for it removes the confounding and, at the same time, blocks part of the effect we want to measure. This is called **time-varying confounding**, and it is the reason a whole family of methods, the **g-methods** of James Robins, exists:

- **The g-formula (g-computation).** Model how each variable evolves given the past, then *simulate* forward with the treatment set to the policy of interest. This is a generative approach and pairs naturally with the sequence models of Rungs 4 and 5.
- **Marginal structural models with inverse probability weighting.** Model the probability that each patient received the treatment they actually received, and weight each patient by the inverse of that probability. The weighted data look like a trial in which treatment did not depend on history.
- **Target trial emulation** (Hernán and Robins). A design discipline more than a model: write down the randomized trial you wish you had (eligibility, time zero, treatment strategies, follow-up, outcome) and then build its analog from records. In Figure 2, defining time zero properly (the day each patient first becomes eligible) and comparing "start now" with "do not start now" at that moment removes the immortal-time bias.

#### The deep-learning versions

From 2018 on, each g-method acquired a neural counterpart for long, high-dimensional histories:

| Method | Year | Core idea, in one line |
|---|---|---|
| Recurrent Marginal Structural Networks (RMSN) | 2018 | RNNs estimate the treatment probabilities for weighting, and a second RNN predicts outcomes on the weighted data |
| Counterfactual Recurrent Network (CRN) | 2020 | Learns a history representation from which the treatment cannot be predicted (adversarial balancing), then predicts outcomes from it |
| G-Net | 2021 | Neural g-computation: a sequence model of all variables, simulated forward under the chosen policy |
| Counterfactual Gaussian processes (Schulam and Saria) | 2017 | A continuous-time GP whose mean responds to treatments, fitted so that its predictions are counterfactual under stated assumptions; also gives uncertainty |
| TE-CDE ([ICML 2022](https://proceedings.mlr.press/v162/seedat22b.html)) | 2022 | A neural CDE (Rung 4) with balancing, so counterfactuals respect irregular timing |
| Causal Transformer ([ICML 2022](https://arxiv.org/abs/2204.07258)) | 2022 | Three transformer streams for treatments, outcomes and covariates, with a balancing objective |
| G-Transformer ([2024](https://arxiv.org/abs/2406.05504)) | 2024 | Transformer-based g-computation for dynamic treatment regimes |

The balancing methods (CRN, Causal Transformer, TE-CDE) and the g-computation methods (G-Net, G-Transformer) make different bets. Balancing tries to remove the information that predicts treatment from the representation; this can reduce bias but also throws away information about the outcome. G-computation keeps all the information but must model the whole system well, and its errors compound as it simulates forward. Neither is free of the three assumptions above.

**Where it fails.** Nearly all of these papers evaluate on a simulated tumor-growth model or on semi-synthetic data, because real data never show the counterfactual. When positivity fails (no one like this patient was ever treated), a flexible network will still produce an answer, and nothing in the data can say whether it is right. This is the gap Rung 7 tries to fill.

### Rung 7. Mechanistic–neural hybrids, or "digital twins"

**Recap.** Rung 6 learns the effect of treatment from data, which works where the data contain both choices for similar patients. Outside that region, it extrapolates with no anchor. Rung 7 adds an anchor: the parts of the physiology we already know.

**The worked example, from diabetes.** Glucose has one of the oldest mechanistic models in medicine, the **Bergman minimal model** (1979):

$$
\frac{dG}{dt} = -\big(p_1 + X(t)\big) G(t) + p_1 G_b + \frac{R_a(t)}{V},
\qquad
\frac{dX}{dt} = -p_2 X(t) + p_3 \big(I(t) - I_b\big).
$$

Every symbol:

- $G(t)$ is blood glucose and $G_b$ is its fasting (basal) level. $I(t)$ is plasma insulin and $I_b$ its basal level.
- $X(t)$ is the *action* of insulin, which lags behind insulin itself because insulin has to move from the blood into tissue.
- $p_1$ is how fast glucose returns to baseline on its own ("glucose effectiveness"). $p_2$ is how fast insulin action fades. $p_3$ is how strongly extra insulin builds up action. The ratio $p_3/p_2$ is **insulin sensitivity**, a number that differs a lot between people and is the heart of type 2 diabetes.
- $R_a(t)$ is the rate at which glucose from a meal appears in the blood, and $V$ is the volume it spreads into.

In words, the first equation says glucose is pulled back toward baseline, faster when insulin is acting, and pushed up by meals. The second says insulin action builds up when insulin is above baseline and fades otherwise. Its larger descendant, the **UVA/Padova simulator**, has been accepted by the FDA as a substitute for animal trials in testing insulin dosing algorithms, which says something about how far such models can be trusted within their range.

**The hybrid idea.** Keep the equations, and let neural networks do two jobs the equations cannot:

1. **Personalize.** An encoder reads a patient's history and outputs their parameters ($p_1, p_2, p_3$, and so on). Every patient gets their own instance of the model, which is what "digital twin" means in its narrow sense.
2. **Correct.** Add a learned residual term to the right-hand side, for what the equations miss (stress, exercise, hormones):
   $$
   \frac{dG}{dt} = \underbrace{\text{(Bergman terms)}}_{\text{known}} + \underbrace{r_\phi\big(G, X, \text{context}\big)}_{\text{learned residual}} .
   $$
   This is sometimes called a **universal differential equation**. The residual is penalized so that it stays small and the known terms carry most of the explanation.

Recent work in this spirit includes [Hybrid² neural ODEs for glycemic response](https://arxiv.org/abs/2402.17233) (2024), a [physiologically constrained neural network twin for type 1 diabetes](https://arxiv.org/abs/2508.05705) (2025), and, closest to the causal question, [doubly robust causal digital twins](https://arxiv.org/pdf/2610.31706) (2026). That last paper makes the cleanest statement of the division of labor: where the data contain patients who followed a treatment strategy, a doubly robust estimator lets the *data* decide; where no one followed it, the *mechanism* extrapolates, and the answer is reported as a range whose width depends on how wrong the mechanism might be. It is shown on GLP-1 drugs and body weight, in simulation.

**The same idea for kidney disease.** The project's simulator already *is* a mechanistic model of this kind. Its core is

$$
\frac{dG_i}{dt} = - d_i(t), \qquad
d_i(t) = d_0 \exp\big(u_i + \beta_{\text{alb}}[\log \text{UACR}_i(t) - \log 10] + \beta_{\text{dm}} \text{DM}_i + \dots\big) \times M_{\text{treat}}(t) \times M_{\text{AKI}}(t),
$$

where $G_i$ is true kidney function, $d_i(t)$ its yearly rate of loss, $u_i$ the patient's own tendency to progress, UACR the urine albumin-to-creatinine ratio, and $M_{\text{treat}}$ and $M_{\text{AKI}}$ multipliers for treatment and past kidney injuries (see `ProgressionParams` in `synthetic/ckd/config.py` for every term). A hybrid model for real data would keep this *form* (loss of function at a rate driven by albuminuria, blood pressure and glucose, slowed multiplicatively by treatment, with an acute dip for SGLT2 inhibitors) and learn the parts we do not know well: the patient's $u_i$ from their history, the size of the treatment multipliers, and a residual.

**Neural operators as a lens on the same problem.** A **neural operator** (DeepONet, Fourier neural operators) learns a map from *functions to functions*. Here the input function is a treatment schedule $a(\cdot)$ together with the patient's history, and the output function is the whole future trajectory $Y(\cdot)$. Starting a drug in month 3 and starting it in month 30 are then two inputs to one learned map, not two separate models. This is a useful way to look at Rungs 4, 6 and 7 rather than a separate family, and the causal problems of Rung 6 apply to it unchanged: an operator trained on usual-care records learns how treated patients fared, not what the treatment does. Related digital-twin work includes a [framework for type 2 diabetes digital twins](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10853398/) (2024) and [DT4PCP](https://arxiv.org/abs/2507.07809) (2025).

**Where it fails.** The mechanism can be wrong, and then it extrapolates confidently in the wrong direction. Fitting ODEs is slower and more fragile than training a transformer. And mechanisms exist for only some quantities: there is a good one for glucose, a decent one for kidney function, and none for "the next diagnosis code".

### A side branch: multimodal models

A separate line of work reads images, for example **retinal photographs**. The retina's blood vessels are the only small vessels we can photograph without a needle, and they change with diabetes and high blood pressure in ways that track kidney damage. [DeepDKD](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10654858/) (2023) detects diabetic kidney disease from retinal photos in multiethnic cohorts and predicts its onset. Large multimodal models that read lab charts as images are a newer variant. These are valuable mainly as *new inputs*, an extra view of the hidden state, and they plug into any rung above. For this repository they are low priority: they need imaging data that neither Synthea, the simulator, nor MIMIC-IV supply for chronic kidney disease.

---

## 4. The landscape on one page

The six difficulties from Section 2 were: (a) irregular timing, (b) measurement noise, (c) informative missingness, (d) dropout and competing events, (e) confounding, (f) treatments that change dynamics.

| Rung | Answers | Handles | Typical data size | Main risk |
|---|---|---|---|---|
| 1. Mixed-effects slopes | Forecast (linear), uncertainty | (b), partly (f) with piecewise slopes | Hundreds of patients | Straight lines; biased by dropout |
| 2. Landmark GBDT / KFRE | Risk of one event | (b), (c) by tolerance | Thousands | No trajectory; "drug as feature" is not causal |
| 3. Joint models | Forecast with dropout | (b), (d) | Hundreds to thousands | Slow; simple trajectories |
| 4. Continuous-time deep | Forecast, uncertainty | (a), (b), (c) | Thousands+ | Not causal |
| 5. Generative foundation | Forecast of everything, uncertainty | (a), (c), partly (d) | Millions | Scale does not remove confounding |
| 6. Counterfactual sequence | All three questions, inside the data's support | (a), (e), (f) | Thousands+ | Untestable assumptions; positivity |
| 7. Mechanistic hybrid | All three, including beyond the data's support | (b), (e), (f), extrapolation | Hundreds+ | Wrong mechanism, confidently wrong |

Two observations. First, the rungs combine more than they compete: the strongest current work is a Rung 4 or 5 *architecture*, trained with a Rung 6 *objective*, anchored by a Rung 7 *structure*, and evaluated against Rung 1 to 3 *baselines*. Second, every method above Rung 3 is hard to evaluate on real data, because real data never contain the counterfactual. That second observation is where this project has an advantage.

---

## 5. Directions for this project

### What the repository already has

- A pipeline from records to sequences, with visits, time gaps and landmarks, reading MEDS, so the same code runs on Synthea, the simulator and MIMIC-IV.
- Three sequence encoders (LSTM, BEHRT-style transformer, hierarchical transformer) with discrete-time survival heads, which is Rung 3's survival half.
- KFRE and CKD-EPI 2021 in `clinical/kidney.py`.
- A **mechanistic CKD simulator** with a true hidden state, realistic record-keeping, confounded prescribing, competing dialysis and death, and **common random numbers**, so that two runs under different treatment policies differ only by the policy. Figure 1 is the result.

That last item is rare. The standard benchmark for the Rung 6 methods is a simulated lung-cancer tumor-growth model with chemotherapy and radiotherapy. It is clean, but it looks nothing like a health record: no visit process, no coding, no lab equations, no loss to follow-up. A simulator that writes a realistic record *and* keeps per-patient counterfactual truth for a drug class with known trial effects (DAPA-CKD, EMPA-KIDNEY, CREDENCE) is a better testbed than most published work uses.

### Direction A (recommended first): a counterfactual eGFR trajectory benchmark

Build the scoreboard before the models. Use the simulator to produce cohorts under usual care (the training data) together with the truth under alternative policies (the answers). Define three tasks at a landmark:

1. **Factual forecast.** Predict the measured eGFR over the next three years under the care the patient actually gets. Score with CRPS (continuous ranked probability score, which rewards a forecast distribution for being both sharp and right) and with the coverage of 80% and 95% intervals.
2. **Individual counterfactual.** Predict the true eGFR trajectory under "start SGLT2 inhibitor now" and under "do not start", and score the *difference* against the simulator's paired truth. The standard metric is PEHE (precision in estimating heterogeneous effects, the root mean squared error of the predicted individual effect).
3. **Policy value.** Estimate the five-year risk of kidney failure in the whole cohort under each policy, and compare with the truth.

Then add two **knobs** that the simulator can expose: how strongly prescribing depends on the last eGFR and albuminuria (confounding strength), and how rarely certain patients are treated (positivity). The headline result of such a benchmark is a chart of error against confounding strength for each method. Naive models (Rung 2 with a drug feature, Rung 5 with a drug token) should degrade as confounding grows; causal ones should degrade less, until positivity runs out.

The baselines are already mostly in reach: a piecewise mixed model (Rung 1, `statsmodels` or `lme4`), a landmark GBDT and KFRE (Rung 2), the existing survival encoders (Rung 3), and a target-trial-emulation analysis with inverse probability weighting (Rung 6 classical). This direction produces something publishable even if no new model wins.

### Direction B (needed for everything else): measurements as first-class tokens

Today the sequence models read codes. Every question in this page is about a *value*. The extension is to represent each event as a triplet of time, code and value, which MEDS already stores (`numeric_value`), and to give the models a way to read and to *predict* values:

- **Reading values.** Two common options: bin each lab into quantiles and treat the bin as part of the token (what Delphi-2M, CoMET and ETHOS do), or embed the code and add a learned function of the standardized value (keeps precision, needs care with lab-specific scales). Comparing the two on the simulator is a small, useful study.
- **Predicting values.** Add a forecast head that outputs a distribution over eGFR at several horizons, for example quantiles or a mixture of Gaussians, trained with a proper scoring rule. This turns the project's "prognostic forecast" application from planned into built.
- **Continuous time.** Try a neural CDE or GRU-D encoder next to the transformers, since Rung 4's main advantage (natural handling of gaps) is exactly what the project's own README says makes records different from DNA.

### Direction C (the research bet): a hybrid kidney twin

Fit a model whose form follows the simulator's physiology but whose parameters come from data:

$$
\frac{d\hat G_i}{dt} = - \hat d_0 \exp\big(\hat u_i(\bar H_t) + \hat\beta^\top x_i(t)\big) \cdot \prod_k \hat M_k^{ a_{ik}(t)} + r_\phi(\cdot),
$$

where $\hat u_i(\bar H_t)$ is a sequence encoder (one of the existing ones) that maps the history to the patient's tendency to progress, $x_i(t)$ are the current albuminuria, blood pressure and HbA1c, $a_{ik}(t)$ indicates whether drug $k$ is on, $\hat M_k$ is that drug's learned multiplier on the rate of decline, and $r_\phi$ is a small penalized residual. The observation model turns $\hat G_i$ into creatinine and then into eGFR with the CKD-EPI equation, plus noise, so the model learns about the true state through the same lens the lab uses.

Then ask the question Rung 7 exists for: when positivity is broken on purpose in the simulator (for example, no one with eGFR below 25 is ever started on the drug), does the hybrid's counterfactual for those patients stay close to the truth while a flexible Causal Transformer's does not? A clean yes or no on that question, measured against known truth, is a genuine contribution. The doubly robust framing of [Cao (2026)](https://arxiv.org/pdf/2610.31706) is the natural way to combine the hybrid with Direction A's weighting estimators.

### Direction D: glucose, and how it splits with ssl-lab

Glucose lives on two time scales, and they belong in different places:

- **Minutes to hours** (continuous glucose monitors, meals, insulin, walks): this is ssl-lab's [digital phenotyping](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/README.md) work. The open-source `simglucose` package implements the 2008 UVA/Padova model and could provide ground-truth counterfactuals there, in the same way the CKD simulator does here. The hybrid template of Direction C carries over directly, with Bergman's equations in place of the kidney ones.
- **Months to years** (HbA1c, drug intensification, complications such as kidney disease): this belongs in `ehr-sequencing`, and it couples to kidney disease, since HbA1c already drives the simulator's rate of decline. A small extension of the simulator with an HbA1c state that responds to metformin, SGLT2 inhibitors, GLP-1 agonists and insulin would let one benchmark ask about both organs.

The shared abstraction is the one the applications page already names: an action is a learned transformation of the patient's state, and a policy is a sequence of them. Direction C is that idea with a physiological prior on the transformation.

### A note on real data

The simulator is where methods can be *scored*; real data is where they must be *checked*. MIMIC-IV is mostly inpatient, so long outpatient eGFR trajectories are thin there; it is good for acute kidney injury and short-term outcomes, less so for chronic slopes over years. For chronic disease trajectories, the data sources that published work uses are UK Biobank with linked primary care, All of Us, national registries (Denmark, Sweden), CPRD in England, and commercial claims-plus-labs databases such as Optum. Before choosing one, it is worth checking which of them can be accessed and exported in MEDS, since that decides how much of the existing pipeline carries over.

### Suggested order

1. **B, first half** (values as tokens, a forecast head, CRPS and coverage), because every later step needs it. Small, and it completes the "prognostic forecast" application.
2. **A** (the benchmark), with the classical baselines and naive deep baselines. This produces the confounding-strength chart.
3. **A plus Rung 6 models** (Causal Transformer or G-Net style, plus TE-CDE if B's continuous-time encoder works out).
4. **C** (the hybrid twin), evaluated on A's positivity-breaking scenario.
5. **D** as the simulator extension that ties diabetes to kidney disease.

---

## Glossary

| Term | Meaning |
|---|---|
| eGFR | Estimated glomerular filtration rate: how much blood the kidneys filter per minute, estimated from creatinine |
| UACR | Urine albumin-to-creatinine ratio: how much protein leaks into urine; a marker of kidney damage |
| HbA1c | Average blood glucose over about three months, as a percentage of hemoglobin that carries glucose |
| SGLT2 inhibitor | A drug class (dapagliflozin, empagliflozin) first used for diabetes, now proven to slow kidney disease |
| BLUP | Best linear unbiased predictor: a mixed model's estimate of one patient's random effect, shrunk toward the average |
| Hazard | The instantaneous risk of an event at a time, given that it has not happened before |
| Confounding by indication | Treatment is given because of the patient's condition, so treatment and outcome are linked by the condition |
| Immortal-time bias | Defining exposure by something that happens later in follow-up, so the exposed must have survived until then |
| Positivity | Every kind of patient had some chance of each treatment choice |
| CRPS | Continuous ranked probability score: a proper score for a forecast distribution against an observed value |
| PEHE | Precision in estimating heterogeneous effects: error of the predicted individual treatment effect |
| Digital twin | A model instance personalized to one patient, used to simulate that patient under different actions |

*This is research software developed on synthetic patients. Nothing here is medical advice.*
