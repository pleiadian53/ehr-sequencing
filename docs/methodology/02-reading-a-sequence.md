# 2 · Reading a sequence

A model that reads a record has two jobs. It has to make sense of what happened within each visit, and it has to connect the visits over the years. The project has three models, and they go about this in different ways.

## Three ways to read

```mermaid
flowchart TB
    subgraph LSTM["LSTM"]
        direction LR
        A1["codes of a visit"] -- "average" --> A2["one vector per visit"] -- "carried forward,<br/>visit by visit" --> A3["summary<br/>of the past"]
    end
    subgraph FLAT["Flat BEHRT"]
        direction LR
        B1["all codes of all visits,<br/>in one long line"] -- "every code looks at<br/>earlier and same-visit codes" --> B2["one vector per code"] -- "average<br/>per visit" --> B3["summary<br/>of the past"]
    end
    subgraph HIER["Hierarchical BEHRT"]
        direction LR
        C1["codes of a visit"] -- "weighted by<br/>importance" --> C2["one vector per visit"] -- "every visit looks at<br/>earlier visits" --> C3["summary<br/>of the past"]
    end
    LSTM ~~~ FLAT ~~~ HIER

    classDef data fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000;
    classDef model fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#000;
    class A1,B1,C1 data;
    class A2,A3,B2,B3,C2,C3 model;
    style LSTM fill:#fafafa,stroke:#999,color:#000
    style FLAT fill:#fafafa,stroke:#999,color:#000
    style HIER fill:#fafafa,stroke:#999,color:#000
```

**The LSTM** averages the codes of a visit into one vector and then goes through the visits one at a time, updating a running memory. It is small and quick to train, which makes it a good first model and a reference for the others.

**Flat BEHRT** is a transformer, after the [BEHRT paper](https://www.nature.com/articles/s41598-020-62922-y) (Li et al., 2020). It lays out all codes of all visits in one long line and lets every code look directly at the codes of earlier visits and of its own. A prescription today can be linked to a diagnosis from six years ago without passing through everything in between. The price is length. A visit can hold ninety codes, so a long history quickly outgrows the 512 codes the model reads by default.

**Hierarchical BEHRT** reads in two stages, as a person might. It first sums up each visit, giving more weight to the codes that matter, and then connects the visits with a transformer. Because the second stage sees one vector per visit and not ninety codes, a patient with fifty visits is a short sequence.

| | LSTM | Flat BEHRT | Hierarchical BEHRT |
|---|---|---|---|
| **Within a visit** | Plain average | Attention between codes | Average weighted by learned importance |
| **Across visits** | Running memory | Attention between codes | Attention between visits |
| **What it knows about time** | The order of visits | Order, age | Order, age, days since the last visit |
| **Code** | [`survival_lstm.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/survival_lstm.py) | [`behrt_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/behrt_survival.py) | [`hierarchical_survival.py`](https://github.com/pleiadian53/ehr-sequencing/blob/main/src/ehrsequencing/models/hierarchical_survival.py) |

## Looking back, never ahead

A forecast made in February may use what was known in February. This sounds obvious, and it is easy to get wrong. A transformer looks at the whole sequence at once unless it is told not to, so its summary of the February visit could contain the hospital stay in June. The model would then score very well in testing and fail in use, where June has not happened yet.

Both transformers therefore use **causal attention**: a visit can look at itself and at earlier visits, and later ones are hidden from it. The LSTM reads from left to right, so it has this property already. The test suite checks it for all three models by changing what happens after a visit and confirming that the forecast made at that visit stays exactly the same.

Here the word "causal" only means that information flows forward in time. Whether a treatment *causes* an improvement is a different question, and the [applications overview](../applications/README.md#intervention-modeling) takes it up.

## Learning the language first

Labelled outcomes are scarce, while unlabelled records are plentiful. A model can learn from those first, by playing a fill-in-the-blank game: some codes in a record are hidden, and the model guesses them from the rest. To do well it has to learn which codes go together, for example that insulin tends to come with diabetes. This is **masked language modeling**, the way BERT learned from text, and `BEHRTForMLM` does it for records. For this game the model may look in both directions, since nothing is being forecast.

The pretrained model can then be adapted to a task. Retraining all of its weights on a small dataset can undo what it has learned, so the toolkit also supports **LoRA**, which keeps the original weights and trains a small correction on top.

Both transformers are covered part by part in the [discrete-time survival series](../methods/discrete_time_survival_analysis/README.md), which starts from [how BEHRT represents a record](../methods/discrete_time_survival_analysis/00_behrt_model_overview.md).

**Next:** [3 · Forecasting and scoring](03-forecasting-and-scoring.md)
