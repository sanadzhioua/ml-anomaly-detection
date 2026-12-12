"""
Isolation Forest Model for Anomaly Detection

Baseline unsupervised model for comparison.
Fast, interpretable, good for high-dimensional sparse features.
"""

import numpy as np
import joblib
import time
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class IsolationForestConfig:
    n_estimators: int = 200
    max_samples: str = "auto"
    contamination: float = 0.1
    max_features: float = 1.0
    bootstrap: bool = False
    n_jobs: int = -1
    random_state: int = 42
    verbose: int = 0


class IsolationForestModel:
    """
    Wrapper for scikit-learn Isolation Forest with preprocessing pipeline.

    Features:
    - Automatic preprocessing (StandardScaler)
    - Configurable hyperparameters
    - Anomaly scoring with decision_function
    - Model persistence (joblib)
    - Inference latency tracking
    """

    def __init__(self, config: Optional[IsolationForestConfig] = None):
        self.config = config or IsolationForestConfig()
        self.pipeline: Optional[Pipeline] = None
        self.is_fitted = False
        self.feature_names: Optional[list] = None
        self.training_time: float = 0.0
        self.inference_times: list = []

    def build_pipeline(self) -> Pipeline:
        """Build sklearn pipeline with scaler + isolation forest"""
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", IsolationForest(
                n_estimators=self.config.n_estimators,
                max_samples=self.config.max_samples,
                contamination=self.config.contamination,
                max_features=self.config.max_features,
                bootstrap=self.config.bootstrap,
                n_jobs=self.config.n_jobs,
                random_state=self.config.random_state,
                verbose=self.config.verbose
            ))
        ])

    def fit(self, X: np.ndarray, feature_names: Optional[list] = None) -> "IsolationForestModel":
        """Train the model"""
        start = time.perf_counter()

        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X)
        self.is_fitted = True
        self.feature_names = feature_names
        self.training_time = time.perf_counter() - start

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly labels (1=normal, -1=anomaly)"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.pipeline.predict(X)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (lower = more anomalous)"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        # IsolationForest decision_function: higher = more normal
        return self.pipeline.decision_function(X)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return a bounded anomaly score comparable across batches."""
        return 1.0 / (1.0 + np.exp(self.score_samples(X)))

    def predict_with_timing(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with latency measurement per sample"""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = np.zeros(len(X), dtype=int)
        latencies = np.zeros(len(X), dtype=float)

        for i in range(len(X)):
            start = time.perf_counter_ns()
            pred = self.pipeline.predict(X[i:i+1])
            latency_ns = time.perf_counter_ns() - start
            predictions[i] = pred[0]
            latencies[i] = latency_ns / 1_000_000  # ms

        self.inference_times.extend(latencies)
        return predictions, latencies

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters"""
        return {
            "model_type": "IsolationForest",
            "config": self.config.__dict__,
            "training_time_sec": self.training_time,
            "avg_inference_ms": np.mean(self.inference_times) if self.inference_times else 0,
            "n_features": len(self.feature_names) if self.feature_names else 0,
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
            "inference_times": self.inference_times
        }, path)

    @classmethod
    def load(cls, path: str) -> "IsolationForestModel":
        """Load model from disk"""
        data = joblib.load(path)
        model = cls(config=data["config"])
        model.pipeline = data["pipeline"]
        model.feature_names = data["feature_names"]
        model.training_time = data["training_time"]
        model.inference_times = data["inference_times"]
        model.is_fitted = True
        return model


def train_isolation_forest(
    X: np.ndarray,
    config: Optional[IsolationForestConfig] = None,
    feature_names: Optional[list] = None
) -> IsolationForestModel:
    """Convenience function to train Isolation Forest"""
    model = IsolationForestModel(config)
    return model.fit(X, feature_names)