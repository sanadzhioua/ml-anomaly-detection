"""
Unit tests for feature extraction modules
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.features.temporal import TemporalFeatureExtractor, TemporalConfig
from src.features.sequential import SequentialFeatureExtractor, SequentialConfig
from src.features.graph import GraphFeatureExtractor, GraphConfig


@pytest.fixture
def sample_sysmon_data():
    """Generate sample Sysmon data for testing"""
    np.random.seed(42)
    n_events = 1000
    users = [f"USER{i:03d}" for i in range(1, 6)]
    event_ids = [1, 3, 5, 7, 8, 10, 11, 22]
    images = [
        "C:\\Windows\\System32\\cmd.exe",
        "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        "C:\\Windows\\explorer.exe",
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Windows\\System32\\svchost.exe",
    ]

    base_time = datetime(2024, 1, 1, 0, 0, 0)
    data = []

    for i in range(n_events):
        user = np.random.choice(users)
        event_id = np.random.choice(event_ids)
        image = np.random.choice(images)

        event = {
            "event_id": event_id,
            "timestamp": base_time + timedelta(seconds=np.random.exponential(10) * i),
            "process_guid": f"{{{np.random.randint(1000000, 9999999)}}}",
            "process_id": np.random.randint(1000, 9999),
            "image": image,
            "user": user,
            "parent_process_guid": f"{{{np.random.randint(1000000, 9999999)}}}" if event_id == 1 else "",
            "parent_process_id": np.random.randint(1000, 9999) if event_id == 1 else 0,
            "parent_image": np.random.choice(images) if event_id == 1 else "",
            "command_line": f"{image} /c test" if np.random.random() < 0.3 else "",
            "destination_ip": f"192.168.1.{np.random.randint(1, 255)}" if event_id == 3 else "",
            "destination_port": np.random.choice([80, 443, 53]) if event_id == 3 else 0,
            "destination_hostname": "example.com" if event_id == 3 else "",
            "source_ip": f"192.168.1.{np.random.randint(1, 255)}" if event_id == 3 else "",
            "source_port": np.random.randint(49152, 65535) if event_id == 3 else 0,
            "protocol": "TCP" if event_id == 3 else "",
            "target_filename": f"C:\\Users\\{user}\\file.txt" if event_id == 11 else "",
            "query_name": "example.com" if event_id == 22 else "",
            "query_type": "A" if event_id == 22 else "",
            "query_results": "93.184.216.34" if event_id == 22 else "",
            "label": "benign",
            "mitre_technique": "",
        }
        data.append(event)

    return pd.DataFrame(data)


class TestTemporalFeatureExtractor:
    """Tests for temporal feature extraction"""

    def test_fit_transform(self, sample_sysmon_data):
        config = TemporalConfig(window_sizes=[60, 300], aggregation_functions=["count", "mean"])
        extractor = TemporalFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        assert not features.empty
        assert "user" in features.columns
        assert len(features) == sample_sysmon_data["user"].nunique()

        # Check expected feature columns exist
        expected_prefixes = ["count_", "iat_", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "burstiness_", "entropy_"]
        for prefix in expected_prefixes:
            matching = [c for c in features.columns if c.startswith(prefix)]
            assert len(matching) > 0, f"No features with prefix {prefix}"

    def test_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["event_id", "timestamp", "user", "process_guid", "image"])
        extractor = TemporalFeatureExtractor()
        features = extractor.fit_transform(empty_df)
        assert features.empty

    def test_single_event_per_user(self, sample_sysmon_data):
        # Reduce to 1 event per user
        single = sample_sysmon_data.groupby("user").head(1)
        extractor = TemporalFeatureExtractor()
        features = extractor.fit_transform(single)
        assert not features.empty
        # IAT features should be 0 for single events
        iat_cols = [c for c in features.columns if c.startswith("iat_")]
        for col in iat_cols:
            assert features[col].iloc[0] == 0.0


class TestSequentialFeatureExtractor:
    """Tests for sequential feature extraction"""

    def test_fit_transform(self, sample_sysmon_data):
        config = SequentialConfig(ngram_range=(2, 3), max_features=100, sequence_length=20)
        extractor = SequentialFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        assert not features.empty
        assert "user" in features.columns
        assert len(features) == sample_sysmon_data["user"].nunique()

        # Check LSTM sequences stored
        assert hasattr(extractor, "lstm_sequences_")
        assert extractor.lstm_sequences_.shape == (len(features), 20)

    def test_ngram_features(self, sample_sysmon_data):
        config = SequentialConfig(ngram_range=(2, 2), max_features=50)
        extractor = SequentialFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        ngram_cols = [c for c in features.columns if c.startswith("eid_ngram_")]
        assert len(ngram_cols) > 0

    def test_command_line_features(self, sample_sysmon_data):
        config = SequentialConfig()
        extractor = SequentialFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        cmd_cols = [c for c in features.columns if c.startswith("cmd_")]
        assert len(cmd_cols) > 0

    def test_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["event_id", "timestamp", "user", "process_guid", "image", "command_line"])
        extractor = SequentialFeatureExtractor()
        features = extractor.fit_transform(empty_df)
        assert features.empty


class TestGraphFeatureExtractor:
    """Tests for graph feature extraction"""

    def test_fit_transform(self, sample_sysmon_data):
        config = GraphConfig(max_nodes=1000, edge_types=["process_tree", "network", "file", "registry"])
        extractor = GraphFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        assert not features.empty
        assert "user" in features.columns
        assert len(features) == sample_sysmon_data["user"].nunique()

        # Check basic graph features
        expected = ["num_nodes", "num_edges", "density", "degree_mean", "degree_std"]
        for exp in expected:
            matching = [c for c in features.columns if exp in c]
            assert len(matching) > 0, f"Missing feature: {exp}"

    def test_process_tree_features(self, sample_sysmon_data):
        config = GraphConfig()
        extractor = GraphFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        tree_cols = [c for c in features.columns if "tree_" in c]
        assert len(tree_cols) > 0

    def test_network_features(self, sample_sysmon_data):
        config = GraphConfig()
        extractor = GraphFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        net_cols = [c for c in features.columns if c.startswith("net_")]
        assert len(net_cols) > 0

    def test_file_features(self, sample_sysmon_data):
        config = GraphConfig()
        extractor = GraphFeatureExtractor(config)
        features = extractor.fit_transform(sample_sysmon_data)

        file_cols = [c for c in features.columns if c.startswith("file_")]
        assert len(file_cols) > 0

    def test_empty_dataframe(self):
        empty_df = pd.DataFrame(columns=["event_id", "timestamp", "user", "process_guid", "image"])
        extractor = GraphFeatureExtractor()
        features = extractor.fit_transform(empty_df)
        assert features.empty


class TestFeatureIntegration:
    """Integration tests for combined feature extraction"""

    def test_all_extractors_produce_same_users(self, sample_sysmon_data):
        """All extractors should produce features for same users"""
        temporal = TemporalFeatureExtractor().fit_transform(sample_sysmon_data)
        sequential = SequentialFeatureExtractor().fit_transform(sample_sysmon_data)
        graph = GraphFeatureExtractor().fit_transform(sample_sysmon_data)

        assert set(temporal["user"]) == set(sequential["user"]) == set(graph["user"])

    def test_feature_dimensions_reasonable(self, sample_sysmon_data):
        """Feature dimensions should be reasonable"""
        temporal = TemporalFeatureExtractor().fit_transform(sample_sysmon_data)
        sequential = SequentialFeatureExtractor().fit_transform(sample_sysmon_data)
        graph = GraphFeatureExtractor().fit_transform(sample_sysmon_data)

        # Each should have user + feature columns
        assert temporal.shape[1] > 5
        assert sequential.shape[1] > 5
        assert graph.shape[1] > 5

        # No NaN values
        assert not temporal.drop(columns=["user"]).isna().any().any()
        assert not sequential.drop(columns=["user"]).isna().any().any()
        assert not graph.drop(columns=["user"]).isna().any().any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])