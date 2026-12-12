# Architecture

```mermaid
flowchart LR
    A[CSV or Parquet events] --> B[User and five-minute window]
    B --> C[Split by user]
    C --> D[Fit features on normal training windows]
    D --> E[Score validation and test windows]
    E --> F[Choose thresholds on validation]
    F --> G[Report metrics and ranked test alerts]
```

Each event belongs to exactly one UTC window. Features and labels are joined by window ID. An anomalous event makes its window anomalous. User identifiers, labels, scenario names and MITRE tags are excluded from the model inputs.

The tabular models consume temporal counts, sequential n-grams and transitions, and process/network/file graph statistics. The LSTM consumes one-hot encoded event sequences from the same windows. Padding uses zero vectors, and unseen event types have their own channel.

Isolation Forest serves as the baseline. Its configuration is reused without graph features for the ablation. Every model is fitted on normal training windows. The validation set selects thresholds and the model used for the error report. Test users are held out throughout training.

The CLI stores fitted extractors, model thresholds, split identities and the model weights. Evaluation of a saved bundle uses the same transformations and thresholds. CSV exports record the ranked alerts, their true labels, and the split manifest.
