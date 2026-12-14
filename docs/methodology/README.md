# Methodology

How a medical record becomes a sequence, how a model reads it, and how we find out whether its forecasts can be trusted.

![On the left, a cloud of medical codes. In the middle, a double helix whose rungs are 72 visits over ten years, descending as kidney function falls. On the right, a fan of possible futures.](../images/record-to-sequence.svg)

***Figure 1.** One record, its sequence and its possible futures. The patient is synthetic, made with [Synthea](https://github.com/synthetichealth/synthea), and the futures are drawn.*

A health record is written for billing and for looking things up, one entry at a time. The course of a disease is in there, but it is spread over tables and has to be put back together. The three pages of this series follow one patient through that work, from the rows in a database to a forecast.

| Page | The question it answers |
|---|---|
| **[1 · From codes to a sequence](01-from-codes-to-a-sequence.md)** | What is a visit, what order do codes go in, and where does time come in? |
| **[2 · Reading a sequence](02-reading-a-sequence.md)** | How do the three models differ, and how are they kept from looking into the future? |
| **[3 · Forecasting and scoring](03-forecasting-and-scoring.md)** | What exactly does a model predict, and how do we know it is any good? |

```mermaid
flowchart LR
    R["Rows of codes"] --> V["Visits"] --> S["Sequence"]
    S --> L["LSTM"] & B["Flat BEHRT"] & H["Hierarchical BEHRT"]
    L & B & H --> F["Forecast head<br/>chance of the event at each coming visit"]
    F --> M["Scores on patients<br/>the model has not seen"]

    classDef data fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000;
    classDef model fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#000;
    class R,V,S,M data;
    class L,B,H,F model;
```

The three models take the same sequences and share the same forecast head and the same scores. When one of them does better, the difference comes from how it reads the sequence.

For more depth, the [discrete-time survival series](../methods/discrete_time_survival_analysis/README.md) goes through the transformer models part by part, and [Predicting without seeing the future](../methods/causal_survival_analysis/causal-survival-analysis-1.md) explains the mistake that this design is built to avoid.
