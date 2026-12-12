"""
Gaussian Mixture Model for Anomaly Detection

Probabilistic model for density estimation.
Good for capturing multi-modal normal behavior distributions.
"""

import numpy as np
import joblib
import time
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class GMMConfig:
    n_components: int = 8
    covariance_type: str = "full"  # full, tied, diag, spherical
    max_iter: int = 200
    n_init: int = 10
    init_params: str = "kmeans"
    random_state: int = 42
    warm_start: bool = False
    verbose: int = 0


class GMMModel:
    """
    Wrapper for scikit-learn Gaussian Mixture Model with preprocessing.

    Features:
    - Automatic preprocessing (StandardScaler)
    - Configurable covariance types
    - Density-based anomaly scoring (negative log-likelihood)
    - Model persistence (joblib)
    - Inference latency tracking
    - BIC/AIC for model selection
    """

    def __init__(self, config: Optional[GMMConfig] = None):
        self.config = config or GMMConfig()
        self.pipeline: Optional[Pipeline] = None
        self.gmm: Optional[GaussianMixture] = None
        self.is_fitted = False
        self.feature_names: Optional[list] = None
        self.training_time: float = 0.0
        self.inference_times: list = []
        self.bic: float = 0.0
        self.aic: float = 0.0
        self.threshold: float = 0.0

    def build_pipeline(self) -> Pipeline:
        """Build sklearn pipeline with scaler + GMM"""
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianMixture(
                n_components=self.config.n_components,
                covariance_type=self.config.covariance_type,
                max_iter=self.config.max_iter,
                n_init=self.config.n_init,
                init_params=self.config.init_params,
                random_state=self.config.random_state,
                warm_start=self.config.warm_start,
                verbose=self.config.verbose
            ))
        ])

    def fit(self, X: np.ndarray, feature_names: Optional[list] = None) -> "GMMModel":
        """Train the GMM"""
        start = time.perf_counter()

        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X)
        self.gmm = self.pipeline.named_steps["model"]
        self.is_fitted = True
        self.feature_names = feature_names
        self.training_time = time.perf_counter() - start

        # Compute BIC/AIC on scaled data
        X_scaled = self.pipeline.named_steps["scaler"].transform(X)
        self.bic = self.gmm.bic(X_scaled)
        self.aic = self.gmm.aic(X_scaled)

        # Compute anomaly threshold (95th percentile of negative log-likelihood)
        self._compute_threshold(X)

        return self

    def _compute_threshold(self, X: np.ndarray, percentile: float = 95) -> None:
        """Compute anomaly threshold from training negative log-likelihoods"""
        scores = -self.score_samples(X)
        self.threshold = float(np.percentile(scores, percentile))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster assignments"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_scaled = self.pipeline.named_steps["scaler"].transform(X)
        return self.gmm.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster probabilities"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_scaled = self.pipeline.named_steps["scaler"].transform(X)
        return self.gmm.predict_proba(X_scaled)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return log-likelihood per sample (higher = more normal)"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_scaled = self.pipeline.named_steps["scaler"].transform(X)
        return self.gmm.score_samples(X_scaled)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (negative log-likelihood, higher = more anomalous)"""
        return -self.score_samples(X)

    def predict_anomaly(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict anomaly labels (1=normal, 0=anomaly)"""
        scores = self.anomaly_score(X)
        thresh = self.threshold if threshold is None else threshold
        return (scores <= thresh).astype(int)

    def predict_with_timing(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with latency measurement per sample"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = np.zeros(len(X), dtype=int)
        latencies = np.zeros(len(X), dtype=float)

        for i in range(len(X)):
            start = time.perf_counter_ns()
            score = self.anomaly_score(X[i:i+1])
            latency_ns = time.perf_counter_ns() - start
            predictions[i] = 1 if score[0] <= self.threshold else 0
            latencies[i] = latency_ns / 1_000_000  # ms

        self.inference_times.extend(latencies)
        return predictions, latencies

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters and stats"""
        return {
            "model_type": "GMM",
            "config": self.config.__dict__,
            "training_time_sec": self.training_time,
            "avg_inference_ms": np.mean(self.inference_times) if self.inference_times else 0,
            "n_components": self.config.n_components,
            "covariance_type": self.config.covariance_type,
            "bic": self.bic,
            "aic": self.aic,
            "threshold": self.threshold,
            "n_features": len(self.feature_names) if self.feature_names else 0,
            "converged": self.gmm.converged_ if self.gmm else False,
        }

    def save(self, path: str) -> None:
        """Save model to disk"""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted model")
        joblib.dump({
            "pipeline": self.pipeline,
            "config": self.config,
            "feature_names": self.feature_names,
            "training_time": self.training_time,
            "inference_times": self.inference_times,
            "bic": self.bic,
            "aic": self.aic,
            "threshold": self.threshold
        }, path)

    @classmethod
    def load(cls, path: str) -> "GMMModel":
        """Load model from disk"""
        data = joblib.load(path)
        model = cls(config=data["config"])
        model.pipeline = data["pipeline"]
        model.gmm = data["pipeline"].named_steps["model"]
        model.feature_names = data["feature_names"]
        model.training_time = data["training_time"]
        model.inference_times = data["inference_times"]
        model.bic = data["bic"]
        model.aic = data["aic"]
        model.threshold = data["threshold"]
        model.is_fitted = True
        return model


def train_gmm(
    X: np.ndarray,
    config: Optional[GMMConfig] = None,
    feature_names: Optional[list] = None
) -> GMMModel:
    """Convenience function to train GMM"""
    model = GMMModel(config)
    return model.fit(X, feature_names)