"""
Temporal Feature Extractor for Sysmon Events

Extracts time-based features from event sequences:
- Event counts per time window
- Inter-arrival times
- Hour-of-day, day-of-week patterns
- Burst detection
- User/session activity rhythms
"""

import numpy as np
import pandas as pd
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class TemporalConfig:
    window_sizes: List[int] = None  # seconds
    aggregation_functions: List[str] = None

    def __post_init__(self):
        if self.window_sizes is None:
            self.window_sizes = [60, 300, 900, 3600]  # 1m, 5m, 15m, 1h
        if self.aggregation_functions is None:
            self.aggregation_functions = ["count", "mean", "std", "min", "max"]


class TemporalFeatureExtractor:
    """
    Extract temporal features from Sysmon event streams.

    Features per window:
    - Event counts (total, per event_id, per user, per process)
    - Inter-arrival time statistics
    - Hour-of-day / day-of-week cyclical encoding
    - Burstiness coefficient
    - Activity entropy
    """

    def __init__(self, config: Optional[TemporalConfig] = None):
        self.config = config or TemporalConfig()
        self.feature_names: List[str] = []

    def fit(self, df: pd.DataFrame) -> "TemporalFeatureExtractor":
        """Learn feature names from data"""
        self.feature_names = self._get_feature_names(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract temporal features"""
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        features_list = []

        # Group by user for per-user temporal patterns
        for user, user_df in df.groupby("user"):
            user_features = self._extract_user_features(user_df)
            user_features["user"] = user
            features_list.append(user_features)

        result = pd.concat(features_list, ignore_index=True) if features_list else pd.DataFrame()
        return result.reindex(columns=self.feature_names, fill_value=0.0).fillna(0.0)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """Generate feature column names"""
        names = ["user"]
        event_ids = df["event_id"].unique() if "event_id" in df.columns else [1, 3, 5, 7, 8, 10, 11, 22]

        for window in self.config.window_sizes:
            # Total count
            names.append(f"count_{window}s")
            # Per event_id
            for eid in event_ids:
                names.append(f"count_eid{eid}_{window}s")
            # Inter-arrival stats
            names.extend([
                f"iat_mean_{window}s", f"iat_std_{window}s",
                f"iat_min_{window}s", f"iat_max_{window}s"
            ])
            # Cyclical time
            names.extend([
                f"hour_sin_{window}s", f"hour_cos_{window}s",
                f"dow_sin_{window}s", f"dow_cos_{window}s"
            ])
            # Burstiness
            names.append(f"burstiness_{window}s")
            # Entropy
            names.append(f"entropy_{window}s")

        return names

    def _extract_user_features(self, user_df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for a single user's event stream"""
        user_df = user_df.sort_values("timestamp").reset_index(drop=True)
        timestamps = user_df["timestamp"].values
        event_ids = user_df["event_id"].values if "event_id" in user_df.columns else np.ones(len(user_df))

        # Inter-arrival times in seconds
        iats = np.diff(timestamps.astype("datetime64[s]").astype(float))

        features = {}
        event_ids_unique = np.unique(event_ids)

        for window in self.config.window_sizes:
            # Assign each event to a window
            window_start = timestamps[0].astype("datetime64[s]").astype(float)
            duration = timestamps[-1].astype("datetime64[s]").astype(float) - window_start
            window_edges = window_start + np.arange(int(duration // window) + 2) * window
            window_indices = np.searchsorted(window_edges, timestamps.astype("datetime64[s]").astype(float), side="right") - 1
            window_indices = np.clip(window_indices, 0, len(window_edges) - 2)

            # Count per window
            total_counts = np.bincount(window_indices, minlength=len(window_edges)-1)
            features[f"count_{window}s"] = float(np.mean(total_counts)) if len(total_counts) > 0 else 0.0

            # Per event_id
            for eid in event_ids_unique:
                mask = event_ids == eid
                if mask.any():
                    eid_counts = np.bincount(window_indices[mask], minlength=len(window_edges)-1)
                    features[f"count_eid{eid}_{window}s"] = float(np.mean(eid_counts))
                else:
                    features[f"count_eid{eid}_{window}s"] = 0.0

            # Inter-arrival stats within windows
            window_iats = []
            for w_idx in range(len(window_edges)-1):
                w_mask = window_indices == w_idx
                if w_mask.sum() > 1:
                    w_iats = iats[w_mask[:-1] & w_mask[1:]]  # iats between consecutive events in window
                    window_iats.extend(w_iats)

            if window_iats:
                features[f"iat_mean_{window}s"] = float(np.mean(window_iats))
                features[f"iat_std_{window}s"] = float(np.std(window_iats))
                features[f"iat_min_{window}s"] = float(np.min(window_iats))
                features[f"iat_max_{window}s"] = float(np.max(window_iats))
            else:
                features[f"iat_mean_{window}s"] = 0.0
                features[f"iat_std_{window}s"] = 0.0
                features[f"iat_min_{window}s"] = 0.0
                features[f"iat_max_{window}s"] = 0.0

            # Cyclical time features (hour of day, day of week)
            hours = np.array([ts.astype("datetime64[h]").astype(int) % 24 for ts in timestamps])
            dow = np.array([ts.astype("datetime64[D]").astype(int) % 7 for ts in timestamps])

            features[f"hour_sin_{window}s"] = float(np.mean(np.sin(2 * np.pi * hours / 24)))
            features[f"hour_cos_{window}s"] = float(np.mean(np.cos(2 * np.pi * hours / 24)))
            features[f"dow_sin_{window}s"] = float(np.mean(np.sin(2 * np.pi * dow / 7)))
            features[f"dow_cos_{window}s"] = float(np.mean(np.cos(2 * np.pi * dow / 7)))

            # Burstiness coefficient (sigma/mu of inter-arrival times)
            if len(iats) > 1 and np.mean(iats) > 0:
                features[f"burstiness_{window}s"] = float(np.std(iats) / np.mean(iats))
            else:
                features[f"burstiness_{window}s"] = 0.0

            # Event type entropy per window
            window_entropies = []
            for w_idx in range(len(window_edges)-1):
                w_mask = window_indices == w_idx
                if w_mask.sum() > 0:
                    w_eids = event_ids[w_mask]
                    _, counts = np.unique(w_eids, return_counts=True)
                    probs = counts / counts.sum()
                    entropy = -np.sum(probs * np.log2(probs + 1e-10))
                    window_entropies.append(entropy)

            features[f"entropy_{window}s"] = float(np.mean(window_entropies)) if window_entropies else 0.0

        return pd.DataFrame([features])


def extract_temporal_features(
    df: pd.DataFrame,
    window_sizes: List[int] = None,
    aggregation_functions: List[str] = None
) -> pd.DataFrame:
    """Convenience function for temporal feature extraction"""
    config = TemporalConfig(window_sizes=window_sizes, aggregation_functions=aggregation_functions)
    extractor = TemporalFeatureExtractor(config)
    return extractor.fit_transform(df)