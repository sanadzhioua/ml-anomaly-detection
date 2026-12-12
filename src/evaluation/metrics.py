"""
Evaluation Metrics for Anomaly Detection

Comprehensive metrics for unsupervised anomaly detection with ground truth labels.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    confusion_matrix
)



@dataclass
class AnomalyMetrics:
    """Container for anomaly detection metrics"""
    precision: float
    recall: float
    f1: float
    accuracy: float
    roc_auc: float
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    latency_mean_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    memory_mb: float
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "tp": self.tp,
            "latency_mean_ms": self.latency_mean_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_p99_ms": self.latency_p99_ms,
            "memory_mb": self.memory_mb,
            "threshold": self.threshold,
        }

    def __str__(self) -> str:
        return (
            f"Precision: {self.precision:.4f} | Recall: {self.recall:.4f} | F1: {self.f1:.4f}\n"
            f"Accuracy: {self.accuracy:.4f} | ROC-AUC: {self.roc_auc:.4f} | PR-AUC: {self.pr_auc:.4f}\n"
            f"TN: {self.tn} | FP: {self.fp} | FN: {self.fn} | TP: {self.tp}\n"
            f"Latency: {self.latency_mean_ms:.2f}ms (P95: {self.latency_p95_ms:.2f}ms, P99: {self.latency_p99_ms:.2f}ms)\n"
            f"Memory: {self.memory_mb:.2f}MB | Threshold: {self.threshold:.4f}"
        )


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    latencies_ms: Optional[np.ndarray] = None,
    memory_mb: float = 0.0,
    threshold: float = 0.0
) -> AnomalyMetrics:
    """
    Compute all anomaly detection metrics.

    Args:
        y_true: Ground truth labels (1=normal, 0=anomaly or similar)
        y_pred: Predicted labels (1=normal, 0=anomaly)
        y_scores: Anomaly scores (higher = more anomalous)
        latencies_ms: Per-sample inference latencies in ms
        memory_mb: Memory usage in MB
        threshold: Decision threshold used

    Returns:
        AnomalyMetrics object with all metrics
    """
    # Ensure binary labels (0/1)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_scores = np.asarray(y_scores).astype(float)

    # Handle label encoding (assume 1=normal, 0=anomaly for sklearn)
    # sklearn expects 1=positive (anomaly), so we may need to flip
    # Our convention: 1=normal, 0=anomaly
    # For metrics: positive class = anomaly (0)
    y_true_sk = 1 - y_true  # 1=anomaly, 0=normal
    y_pred_sk = 1 - y_pred
    y_scores_sk = y_scores

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true_sk, y_pred_sk, labels=[0, 1]).ravel()

    # Classification metrics
    precision = precision_score(y_true_sk, y_pred_sk, zero_division=0)
    recall = recall_score(y_true_sk, y_pred_sk, zero_division=0)
    f1 = f1_score(y_true_sk, y_pred_sk, zero_division=0)
    accuracy = accuracy_score(y_true_sk, y_pred_sk)

    # AUC metrics
    both_classes = len(np.unique(y_true_sk)) == 2
    roc_auc = float(roc_auc_score(y_true_sk, y_scores_sk)) if both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true_sk, y_scores_sk)) if both_classes else float("nan")

    # Latency metrics
    if latencies_ms is not None and len(latencies_ms) > 0:
        latency_mean = float(np.mean(latencies_ms))
        latency_p95 = float(np.percentile(latencies_ms, 95))
        latency_p99 = float(np.percentile(latencies_ms, 99))
    else:
        latency_mean = latency_p95 = latency_p99 = 0.0

    return AnomalyMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        latency_mean_ms=latency_mean,
        latency_p95_ms=latency_p95,
        latency_p99_ms=latency_p99,
        memory_mb=memory_mb,
        threshold=threshold
    )


def compute_precision_at_k(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k_values: List[int]
) -> Dict[int, float]:
    """Compute Precision@K for various K values"""
    results = {}
    ranking = np.argsort(-y_scores, kind="stable")
    for k in k_values:
        if k <= 0:
            raise ValueError("Precision@K needs a positive K.")
        top = ranking[:k]
        results[k] = float(np.mean(y_true[top] == 0)) if len(top) else float("nan")
    return results


def find_optimal_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    metric: str = "f1"
) -> Tuple[float, float]:
    """Find optimal threshold for given metric"""
    y_true_sk = 1 - y_true
    y_scores_sk = y_scores

    precision, recall, thresholds = precision_recall_curve(y_true_sk, y_scores_sk)

    if metric == "f1":
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        best_idx = np.argmax(f1_scores[:-1])  # exclude last (threshold=inf)
        best_threshold = thresholds[best_idx]
        best_score = f1_scores[best_idx]
    elif metric == "precision":
        best_idx = np.argmax(precision[:-1])
        best_threshold = thresholds[best_idx]
        best_score = precision[best_idx]
    elif metric == "recall":
        best_idx = np.argmax(recall[:-1])
        best_threshold = thresholds[best_idx]
        best_score = recall[best_idx]
    else:
        raise ValueError(f"Unknown metric: {metric}")

    return float(best_threshold), float(best_score)


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    metric_func,
    n_bootstrap: int = 1000,
    confidence: float = 0.95
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval for a metric"""
    n_samples = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, n_samples, replace=True)
        try:
            score = metric_func(y_true[indices], y_pred[indices], y_scores[indices])
            bootstrap_scores.append(score)
        except ValueError:
            continue

    if not bootstrap_scores:
        return 0.0, 0.0

    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_scores, alpha * 100)
    upper = np.percentile(bootstrap_scores, (1 - alpha) * 100)
    return float(lower), float(upper)


def compare_models(
    y_true: np.ndarray,
    model_results: Dict[str, Dict[str, np.ndarray]],
    metrics: List[str] = None
) -> pd.DataFrame:
    """
    Compare multiple models on same dataset.

    Args:
        y_true: Ground truth labels
        model_results: Dict of {model_name: {"y_pred": ..., "y_scores": ..., "latencies": ...}}
        metrics: List of metrics to compute (default: all)

    Returns:
        DataFrame with metrics per model
    """
    if metrics is None:
        metrics = ["precision", "recall", "f1", "accuracy", "roc_auc", "pr_auc",
                   "latency_mean_ms", "latency_p95_ms"]

    rows = []
    for model_name, results in model_results.items():
        y_pred = results["y_pred"]
        y_scores = results["y_scores"]
        latencies = results.get("latencies", None)

        m = compute_all_metrics(y_true, y_pred, y_scores, latencies)
        row = {"model": model_name, **m.to_dict()}
        rows.append(row)

    return pd.DataFrame(rows)