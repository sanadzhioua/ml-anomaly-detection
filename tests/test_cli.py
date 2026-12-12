import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.cli import main
from src.reporting import plot_comparison


def test_cli_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    config = tmp_path / "experiment.yaml"
    config.write_text("models:\n  isolation_forest:\n    n_estimators: 8\n", encoding="utf-8")
    trained = tmp_path / "trained"
    evaluated = tmp_path / "evaluated"

    def invoke(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["sysmon-anomaly", *args])
        main()

    previous_threads = torch.get_num_threads()
    try:
        invoke("generate", "--events", "1536", "--users", "16", "--output", str(raw))
        invoke(
            "run",
            "--baseline-only",
            "--config",
            str(config),
            "--data",
            str(raw),
            "--output",
            str(trained),
        )
        invoke("eval", "--models", str(trained), "--data", str(raw), "--output", str(evaluated))
        invoke("benchmark", "--models", str(trained), "--data", str(raw), "--iterations", "1")
    finally:
        torch.set_num_threads(previous_threads)

    columns = ["model", "roc_auc", "pr_auc", "f1", "anomalies_in_top_20"]
    before = pd.read_csv(trained / "model_comparison.csv")[columns]
    after = pd.read_csv(evaluated / "model_comparison.csv")[columns]
    pd.testing.assert_frame_equal(before, after)
    report_image = tmp_path / "result.png"
    plot_comparison(trained, report_image)
    assert report_image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
