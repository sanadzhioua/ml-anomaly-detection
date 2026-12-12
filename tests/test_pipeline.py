from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.demo import demo_events, write_demo
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_precision_at_k,
    find_optimal_threshold,
)
from src.models.gmm import GMMConfig
from src.models.isolation_forest import IsolationForestConfig
from src.models.lstm_ae import LSTMAEConfig
from src.pipeline import AnomalyDetectionPipeline, PipelineConfig, read_events


@pytest.fixture(scope="module")
def experiment() -> AnomalyDetectionPipeline:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = PipelineConfig(
            n_events=2160,
            users=18,
            seed=42,
            attack_ratio=0.20,
            isolation_forest=IsolationForestConfig(n_estimators=12, n_jobs=1),
            gmm=GMMConfig(n_components=2, covariance_type="diag"),
            lstm_ae=LSTMAEConfig(
                hidden_dim=6, latent_dim=3, num_layers=1, dropout=0.0, epochs=2, batch_size=24
            ),
        )
        pipeline = AnomalyDetectionPipeline(config)
        pipeline.run()
        return pipeline
    finally:
        torch.set_num_threads(old_threads)


def test_perfect_anomaly_ranking() -> None:
    truth = np.array([1, 1, 0, 0])
    scores = np.array([0.05, 0.15, 0.85, 0.95])
    threshold, best_f1 = find_optimal_threshold(truth, scores)
    predictions = (scores < threshold).astype(int)
    metrics = compute_all_metrics(truth, predictions, scores)
    assert best_f1 == pytest.approx(1.0)
    assert (metrics.roc_auc, metrics.pr_auc, metrics.f1) == (1.0, 1.0, 1.0)
    assert compute_precision_at_k(truth, scores, [2, 20]) == {2: 1.0, 20: 0.5}


def test_labels_and_windows_share_a_key() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2025-01-01T00:06:00Z",
                "2025-01-01T00:00:01Z",
                "2025-01-01T00:01:00Z",
                "2025-01-01T00:02:00Z",
            ],
            "user": ["a", "a", "a", "b"],
            "event_id": [1, 1, 3, 1],
            "label": ["benign", "benign", "anomaly", "normal"],
        }
    )
    pipeline = AnomalyDetectionPipeline()
    pipeline._prepare_windows(raw)
    assert pipeline.windows["user"].tolist() == ["a", "a", "b"]
    assert pipeline.windows["event_count"].tolist() == [2, 1, 1]
    assert pipeline.labels.tolist() == [0, 1, 1]


def test_vocabulary_is_fitted_on_normal_training_windows_only() -> None:
    config = PipelineConfig(n_events=1440, users=12)
    raw = demo_events(1440, 0.18, 12, 42, 2, 5)
    pipeline = AnomalyDetectionPipeline(config)
    pipeline._prepare_windows(raw)
    pipeline._split()
    test_users = pipeline.split_users["test"]
    pipeline.data.loc[pipeline.data["user"].isin(test_users), "event_id"] = 999
    pipeline._stage_features()
    pipeline._stage_fusion()
    assert 999 not in pipeline.sequential.event_id_vocab
    assert pipeline.graph.scaler.n_samples_seen_ == len(pipeline._select("train", normal_only=True))
    test_rows = pipeline._select("test")
    assert pipeline.lstm_sequences[test_rows, :, 1].sum() > 0
    assert pipeline.fused_features.shape[0] == len(pipeline.labels) == len(pipeline.windows)


def test_models_share_a_disjoint_holdout(experiment: AnomalyDetectionPipeline) -> None:
    train, val, test = map(set, experiment.split_users.values())
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    output = experiment.results["predictions"]
    assert set(output["model"]) == {
        "isolation_forest",
        "isolation_forest_no_graph",
        "lstm_ae",
        "gmm",
    }
    expected_index = set(experiment.results["test_set"]["windows"].index)
    for _, scored in output.groupby("model"):
        assert set(scored.index) == expected_index
        assert len(scored) == len(expected_index)
        assert scored["rank"].tolist() == list(range(1, len(scored) + 1))
        assert scored["anomaly_score"].is_monotonic_decreasing
        assert set(scored["user"]) == test
    assert experiment.results["comparison"]["roc_auc"].between(0, 1).all()


def test_parquet_and_bundle_round_trip(
    experiment: AnomalyDetectionPipeline, tmp_path: Path
) -> None:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source = write_demo(
            experiment.data.drop(columns=["window_id", "normal", "window_start"]),
            tmp_path / "raw",
            "parquet",
        )
        experiment.save_results(tmp_path / "trained")
        reopened = AnomalyDetectionPipeline()
        reopened.load_results(tmp_path / "trained")
        report = reopened.evaluate(source.parent)
    finally:
        torch.set_num_threads(old_threads)
    assert len(read_events(source)) == experiment.config.n_events
    before = experiment.results["comparison"].set_index("model")
    after = report["comparison"].set_index("model")
    pd.testing.assert_frame_equal(
        before[["roc_auc", "pr_auc", "f1"]], after[["roc_auc", "pr_auc", "f1"]]
    )


def test_synthetic_snapshot_is_repeatable() -> None:
    data = demo_events(1440, 0.18, 12, 42, 2, 5)
    same = demo_events(1440, 0.18, 12, 42, 2, 5)
    pd.testing.assert_frame_equal(data, same)
    assert len(data) == 1440
    assert set(data["label"]) == {"benign", "anomaly"}
    assert data["timestamp"].is_monotonic_increasing
