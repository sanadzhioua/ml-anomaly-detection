"""
Unit tests for anomaly detection models
"""

import pytest
import numpy as np
import tempfile
import os

from src.models.isolation_forest import IsolationForestModel, IsolationForestConfig
from src.models.gmm import GMMModel, GMMConfig
from src.models.lstm_ae import LSTMAutoencoderModel, LSTMAEConfig


@pytest.fixture
def sample_data():
    """Generate sample feature data"""
    np.random.seed(42)
    # Normal data (clustered)
    normal = np.random.randn(800, 20) * 0.5
    # Anomalous data (outliers)
    anomaly = np.random.randn(200, 20) * 3 + 5
    X = np.vstack([normal, anomaly])
    y = np.hstack([np.ones(800), np.zeros(200)])  # 1=normal, 0=anomaly
    return X, y


@pytest.fixture
def sample_sequences():
    """Generate sample sequence data for LSTM"""
    np.random.seed(42)
    n_samples = 100
    seq_len = 30
    input_dim = 16

    # Normal sequences (smooth)
    normal = np.cumsum(np.random.randn(n_samples, seq_len, input_dim) * 0.1, axis=1)
    # Anomalous sequences (erratic)
    anomaly = np.random.randn(20, seq_len, input_dim) * 2

    X = np.vstack([normal, anomaly])
    y = np.hstack([np.ones(n_samples), np.zeros(20)])
    return X, y


class TestIsolationForestModel:
    """Tests for Isolation Forest model"""

    def test_fit_predict(self, sample_data):
        X, y = sample_data
        config = IsolationForestConfig(n_estimators=50, contamination=0.2, random_state=42)
        model = IsolationForestModel(config)
        model.fit(X)

        assert model.is_fitted
        assert model.pipeline is not None

        # Predict
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)).issubset({1, -1})  # sklearn convention

    def test_anomaly_score(self, sample_data):
        X, y = sample_data
        config = IsolationForestConfig(n_estimators=50, contamination=0.2, random_state=42)
        model = IsolationForestModel(config)
        model.fit(X)

        scores = model.anomaly_score(X)
        assert scores.shape == (len(X),)
        assert np.all(scores >= 0) and np.all(scores <= 1)

        np.testing.assert_allclose(scores[:1], model.anomaly_score(X[:1]))

        # Anomalies should have higher scores
        anomaly_scores = scores[y == 0]
        normal_scores = scores[y == 1]
        assert anomaly_scores.mean() > normal_scores.mean()

    def test_predict_with_timing(self, sample_data):
        X, y = sample_data
        config = IsolationForestConfig(n_estimators=10, random_state=42)
        model = IsolationForestModel(config)
        model.fit(X)

        preds, latencies = model.predict_with_timing(X[:10])
        assert preds.shape == (10,)
        assert latencies.shape == (10,)
        assert np.all(latencies >= 0)

    def test_save_load(self, sample_data):
        X, y = sample_data
        config = IsolationForestConfig(n_estimators=50, random_state=42)
        model = IsolationForestModel(config)
        model.fit(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            temp_path = f.name

        try:
            model.save(temp_path)
            loaded = IsolationForestModel.load(temp_path)

            assert loaded.is_fitted
            assert loaded.config.n_estimators == config.n_estimators

            # Predictions should match
            orig_preds = model.predict(X[:10])
            loaded_preds = loaded.predict(X[:10])
            np.testing.assert_array_equal(orig_preds, loaded_preds)
        finally:
            os.unlink(temp_path)

    def test_get_params(self, sample_data):
        X, y = sample_data
        config = IsolationForestConfig(n_estimators=100, contamination=0.1, random_state=42)
        model = IsolationForestModel(config)
        model.fit(X)

        params = model.get_params()
        assert params["model_type"] == "IsolationForest"
        assert params["config"]["n_estimators"] == 100
        assert params["config"]["contamination"] == 0.1
        assert "training_time_sec" in params
        assert "avg_inference_ms" in params


class TestGMMModel:
    """Tests for Gaussian Mixture Model"""

    def test_fit_predict(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=4, random_state=42)
        model = GMMModel(config)
        model.fit(X)

        assert model.is_fitted
        assert model.gmm is not None

        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert np.all(preds >= 0) and np.all(preds < config.n_components)

    def test_anomaly_score(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=4, random_state=42)
        model = GMMModel(config)
        model.fit(X)

        scores = model.anomaly_score(X)
        assert scores.shape == (len(X),)
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, -model.score_samples(X))

        # Anomalies should have higher negative log-likelihood
        anomaly_scores = scores[y == 0]
        normal_scores = scores[y == 1]
        assert anomaly_scores.mean() > normal_scores.mean()

    def test_predict_proba(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=3, random_state=42)
        model = GMMModel(config)
        model.fit(X)

        probas = model.predict_proba(X)
        assert probas.shape == (len(X), 3)
        assert np.allclose(probas.sum(axis=1), 1.0)

    def test_bic_aic(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=4, random_state=42)
        model = GMMModel(config)
        model.fit(X)

        assert model.bic > 0
        assert model.aic > 0
        assert model.aic < model.bic  # AIC < BIC for same model

    def test_save_load(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=4, random_state=42)
        model = GMMModel(config)
        model.fit(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            temp_path = f.name

        try:
            model.save(temp_path)
            loaded = GMMModel.load(temp_path)

            assert loaded.is_fitted
            assert loaded.config.n_components == config.n_components
            assert loaded.bic == model.bic
            assert loaded.threshold == model.threshold

            orig_scores = model.anomaly_score(X[:10])
            loaded_scores = loaded.anomaly_score(X[:10])
            np.testing.assert_allclose(orig_scores, loaded_scores)
        finally:
            os.unlink(temp_path)

    def test_get_params(self, sample_data):
        X, y = sample_data
        config = GMMConfig(n_components=5, covariance_type="diag", random_state=42)
        model = GMMModel(config)
        model.fit(X)

        params = model.get_params()
        assert params["model_type"] == "GMM"
        assert params["n_components"] == 5
        assert params["covariance_type"] == "diag"
        assert "bic" in params
        assert "aic" in params


class TestLSTMAutoencoderModel:
    """Tests for LSTM Autoencoder"""

    def test_fit_predict(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=16,
            num_layers=1,
            epochs=5,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)

        # Train only on normal data
        normal_X = X[y == 1]
        model.fit(normal_X[:80], normal_X[80:])

        assert model.is_fitted
        assert model.model is not None

        # Predict
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_anomaly_score(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=16,
            num_layers=1,
            epochs=5,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80], normal_X[80:])

        scores = model.anomaly_score(X)
        assert scores.shape == (len(X),)
        assert np.all(scores >= 0)

        # Anomalies should have higher reconstruction error
        anomaly_scores = scores[y == 0]
        normal_scores = scores[y == 1]
        assert anomaly_scores.mean() > normal_scores.mean()

    def test_reconstruct(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=16,
            num_layers=1,
            epochs=3,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80])

        recon = model.reconstruct(X[:5])
        assert recon.shape == (5, 30, 16)

    def test_get_latent(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=8,
            num_layers=1,
            epochs=3,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80])

        latent = model.get_latent(X[:5])
        assert latent.shape == (5, 8)

    def test_predict_with_timing(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=16,
            num_layers=1,
            epochs=3,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80])

        preds, latencies = model.predict_with_timing(X[:5])
        assert preds.shape == (5,)
        assert latencies.shape == (5,)
        assert np.all(latencies >= 0)

    def test_save_load(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=32,
            latent_dim=16,
            num_layers=1,
            epochs=3,
            batch_size=32,
            sequence_length=30,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80])

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            temp_path = f.name

        try:
            model.save(temp_path)
            loaded = LSTMAutoencoderModel.load(temp_path, device="cpu")

            assert loaded.is_fitted
            assert loaded.config.input_dim == config.input_dim
            assert loaded.threshold == model.threshold

            orig_scores = model.anomaly_score(X[:5])
            loaded_scores = loaded.anomaly_score(X[:5])
            np.testing.assert_allclose(orig_scores, loaded_scores, rtol=1e-4)
        finally:
            os.unlink(temp_path)

    def test_get_params(self, sample_sequences):
        X, y = sample_sequences
        config = LSTMAEConfig(
            input_dim=16,
            hidden_dim=64,
            latent_dim=32,
            num_layers=2,
            epochs=5,
            device="cpu"
        )
        model = LSTMAutoencoderModel(config)
        normal_X = X[y == 1]
        model.fit(normal_X[:80])

        params = model.get_params()
        assert params["model_type"] == "LSTMAutoencoder"
        assert params["config"]["hidden_dim"] == 64
        assert params["config"]["latent_dim"] == 32
        assert params["config"]["num_layers"] == 2
        assert "threshold" in params
        assert "training_history" in params


class TestModelIntegration:
    """Integration tests comparing models"""

    def test_all_models_produce_scores(self, sample_data):
        """Both models produce finite scores, with higher values ranking as more anomalous."""
        X, y = sample_data

        # Isolation Forest
        if_model = IsolationForestModel(IsolationForestConfig(n_estimators=20, random_state=42))
        if_model.fit(X)
        if_scores = if_model.anomaly_score(X)
        assert np.all(if_scores >= 0) and np.all(if_scores <= 1)

        # GMM
        gmm_model = GMMModel(GMMConfig(n_components=4, random_state=42))
        gmm_model.fit(X)
        gmm_scores = gmm_model.anomaly_score(X)
        assert np.isfinite(gmm_scores).all()

    def test_models_rank_anomalies_higher(self, sample_data):
        """All models should rank anomalies higher than normal samples"""
        X, y = sample_data

        if_model = IsolationForestModel(IsolationForestConfig(n_estimators=50, random_state=42))
        if_model.fit(X)

        gmm_model = GMMModel(GMMConfig(n_components=4, random_state=42))
        gmm_model.fit(X)

        if_scores = if_model.anomaly_score(X)
        gmm_scores = gmm_model.anomaly_score(X)

        # AUC should be > 0.5 (better than random)
        from sklearn.metrics import roc_auc_score
        y_sk = 1 - y  # 1=anomaly for sklearn

        if_auc = roc_auc_score(y_sk, if_scores)
        gmm_auc = roc_auc_score(y_sk, gmm_scores)

        assert if_auc > 0.7, f"Isolation Forest AUC too low: {if_auc}"
        assert gmm_auc > 0.7, f"GMM AUC too low: {gmm_auc}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])