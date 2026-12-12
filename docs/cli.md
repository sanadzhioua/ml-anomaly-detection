# CLI

After installation, `sysmon-anomaly` and `python -m src.cli` are equivalent.

| Command | Usage |
| --- | --- |
| `generate` | Write a labelled synthetic CSV or Parquet snapshot. |
| `run` | Train and evaluate the models, then write a report and model bundle. |
| `train` | Train and save the bundle, without evaluating the test set. |
| `eval` | Evaluate a previously saved bundle against a snapshot. |
| `benchmark` | Measure per-window scoring latency on the held-out data. |

```sh
sysmon-anomaly generate --output data/raw/sysmon.parquet
sysmon-anomaly run --config config.yaml --data data/raw --output results/demo
sysmon-anomaly eval --models results/demo --data data/raw/sysmon.parquet --output results/eval
sysmon-anomaly benchmark --models results/demo --data data/raw/sysmon.parquet --iterations 3
```

A data directory must contain one CSV or Parquet file. A labelled input requires `timestamp`, `user`, `event_id` and `label`. Normal labels are `benign` or `normal`. Anomalous labels are `anomaly` or `attack`. Process, destination and file fields contribute to graph features when present.

Use `--seed` with a fixed input snapshot to rerun the group split. Use `--baseline-only` for a shorter run with the Isolation Forest comparison. Use model bundles created locally or obtained from a trusted source, since the preprocessing bundle uses joblib.

Use model bundles generated locally by this CLI or from a source you trust. Saved bundles contain serialized Python model objects.
