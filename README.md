# Sysmon Anomaly Detection

How many suspicious windows make it into an analyst’s first 20 alerts? This project compares Isolation Forest, a Gaussian mixture model and an LSTM autoencoder on labelled, synthetic Sysmon-like Windows telemetry.

![Precision–recall curves and counts of true anomalies in the top 20 alerts](docs/assets/model-comparison.png)

## Measured results

The reference run generated **12,000 events from 60 synthetic users**. It grouped them into **720 five-minute windows** and reserved 12 users for testing. The test set contains 144 windows, including 20 labelled anomalies.

| Model | ROC-AUC | Average precision | F1 | True anomalies in top 20 |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.482 | 0.212 | 0.209 | 5 |
| Gaussian mixture model | 0.589 | 0.193 | 0.253 | 5 |
| LSTM autoencoder | 0.519 | 0.158 | 0.226 | 3 |
| Isolation Forest without graph features | 0.543 | 0.249 | 0.218 | 5 |

Removing graph features increased average precision from 0.212 to 0.249 in this run and left the top-20 count at 5. The test prevalence was 0.139. These measurements describe the synthetic experiment. Performance on live endpoint telemetry remains an open question. [Evaluation protocol and result files](docs/results.md)

## Reproduce the demo

Create and activate a Python 3.11 or 3.12 virtual environment. The dependency file selects the CPU build of PyTorch on Windows and Linux x86-64.

```sh
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
sysmon-anomaly run --config config.yaml --output results/demo
```

The command generates records in memory and saves model weights, calibrated thresholds, the split manifest, ranked predictions and comparison metrics. Add `--baseline-only` to run the two Isolation Forest configurations. To evaluate a new snapshot or reuse a trained bundle, see the [CLI guide](docs/cli.md).

```sh
python -m src.reporting results/demo docs/assets/model-comparison.png
```

## Experimental design

- A sample is a user and a five-minute window. A window is anomalous if any of its events is labelled anomalous.
- User groups are disjoint across training, validation and test. The feature extractors and models are fitted on normal training windows.
- Validation sets the alert threshold for each model. All models rank the same held-out test windows.
- The graph comparison retrains Isolation Forest with the same configuration and split after removing the graph features.

[Architecture](docs/architecture.md) · [CLI](docs/cli.md) · [Evaluation](docs/results.md) · [License](LICENSE)
