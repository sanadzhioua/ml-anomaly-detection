# Evaluation and measured results

## Reference experiment

The input consists of **12,000 inert synthetic Sysmon-like records** generated with seed 42. The generator models three statistical deviations in endpoint telemetry. It changes event timing, event sequences or the diversity of associated file paths. The demo runs on CPU.

| Partition | Distinct users | Windows |
| --- | ---: | ---: |
| Training | 39 | 468 |
| Validation | 9 | 108 |
| Test | 12 | 144 |

The 144 test windows contain 20 anomalies. This gives a positive prevalence of 13.9% and an expected 2.78 anomalies among 20 randomly ordered test windows.

## Metrics

| Model | ROC-AUC | Average precision | F1 | True anomalies in top 20 |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.482 | 0.212 | 0.209 | 5 |
| Gaussian mixture model | 0.589 | 0.193 | 0.253 | 5 |
| LSTM autoencoder | 0.519 | 0.158 | 0.226 | 3 |
| Isolation Forest without graph features | 0.543 | 0.249 | 0.218 | 5 |

![Measured precision–recall comparison and top-20 anomaly counts](assets/model-comparison.png)

Average precision and ROC-AUC use scores oriented so that larger values represent more anomalous windows. F1 uses a threshold chosen on validation. In this split the GMM had the highest ROC-AUC. Isolation Forest without graph features had the highest average precision. At the 20-alert budget it tied the full Isolation Forest and GMM. This shows why both ranking quality and analyst capacity are useful to report.

## Split sensitivity

Two additional seeded splits reuse the same event snapshot. The table reports average precision. The prevalence column shows the fraction of anomalous test windows for each split.

| Seed | Test prevalence | Isolation Forest | Without graph | GMM | LSTM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.139 | 0.212 | 0.249 | 0.193 | 0.158 |
| 2025 | 0.160 | 0.429 | 0.406 | 0.367 | 0.399 |
| 2026 | 0.111 | 0.130 | 0.147 | 0.114 | 0.151 |

Results vary with the held-out users and the model ranking changes across splits. Graph features improve Isolation Forest average precision on the 2025 split. Across the three splits, the version without graph features finds 5, 9 and 2 anomalies in the first 20 alerts. The full version finds 5, 8 and 1. [Split sensitivity CSV](assets/split-sensitivity.csv)

## Reproduction

```sh
sysmon-anomaly generate --output data/raw/sysmon.parquet
sysmon-anomaly run --config config.yaml --data data/raw --output results/demo
sysmon-anomaly eval --models results/demo --data data/raw --output results/reloaded
sysmon-anomaly run --config config.yaml --seed 2025 --data data/raw --output results/replicate-2025
sysmon-anomaly run --config config.yaml --seed 2026 --data data/raw --output results/replicate-2026
python -m src.reporting results/demo docs/assets/model-comparison.png
```

The comparison CSV includes confusion counts and latency per window. The ranked predictions CSV gives the score and true label of every test window for each model. The window manifest records all split assignments.

[Measured comparison CSV](assets/model-comparison.csv) · [Run summary](assets/demo-summary.json)

## Limitations

The labels are defined by the synthetic generator. The experiment compares detectors under controlled conditions on a small number of held-out identities. Generalization to real endpoint telemetry and the effect of changes in user behavior require separate evaluation.
