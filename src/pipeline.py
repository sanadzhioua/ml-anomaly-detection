"""Window-level training and evaluation for Sysmon anomaly detection."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit

from .data.demo import demo_events
from .evaluation.error_analysis import ErrorAnalysisResult, analyze_errors
from .evaluation.metrics import compute_all_metrics, compute_precision_at_k, find_optimal_threshold
from .features.graph import GraphConfig, GraphFeatureExtractor
from .features.sequential import SequentialConfig, SequentialFeatureExtractor
from .features.temporal import TemporalConfig, TemporalFeatureExtractor
from .models.gmm import GMMConfig, GMMModel
from .models.isolation_forest import IsolationForestConfig, IsolationForestModel
from .models.lstm_ae import LSTMAEConfig, LSTMAutoencoderModel

Model = IsolationForestModel | GMMModel | LSTMAutoencoderModel
MODEL_FILES = {
    "isolation_forest": "isolation_forest.pkl",
    "gmm": "gmm.pkl",
    "lstm_ae": "lstm_ae.pt",
    "isolation_forest_no_graph": "isolation_forest_no_graph.pkl",
}


@dataclass
class PipelineConfig:
    seed: int = 42
    n_events: int = 12_000
    attack_ratio: float = 0.18
    users: int = 60
    time_span_hours: int = 24
    data_format: str = "parquet"
    window_minutes: int = 5
    temporal: TemporalConfig = field(default_factory=lambda: TemporalConfig(window_sizes=[60, 300]))
    sequential: SequentialConfig = field(
        default_factory=lambda: SequentialConfig(max_features=96, sequence_length=24)
    )
    graph: GraphConfig = field(default_factory=GraphConfig)
    isolation_forest: IsolationForestConfig = field(
        default_factory=lambda: IsolationForestConfig(n_jobs=1)
    )
    lstm_ae: LSTMAEConfig = field(
        default_factory=lambda: LSTMAEConfig(
            hidden_dim=24, latent_dim=12, num_layers=1, dropout=0.0, epochs=12
        )
    )
    gmm: GMMConfig = field(
        default_factory=lambda: GMMConfig(n_components=4, covariance_type="diag", n_init=2)
    )
    test_size: float = 0.20
    val_size: float = 0.15
    stratify: bool = False
    precision_at_k: list[int] = field(default_factory=lambda: [20])

    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        source = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data = source.get("data", {})
        features = source.get("features", {})
        models = source.get("models", {})
        training = source.get("training", {})
        evaluation = source.get("evaluation", {})
        defaults = cls()

        def options(section: dict[str, Any], key: str, default: Any) -> dict[str, Any]:
            supplied = {
                name: value for name, value in section.get(key, {}).items() if name != "enabled"
            }
            return asdict(default) | supplied

        sequential = options(features, "sequential", defaults.sequential)
        sequential["ngram_range"] = tuple(sequential["ngram_range"])
        return cls(
            seed=source.get("seed", defaults.seed),
            n_events=data.get("n_events", defaults.n_events),
            attack_ratio=data.get("anomaly_ratio", data.get("attack_ratio", defaults.attack_ratio)),
            users=data.get("users", defaults.users),
            time_span_hours=data.get("time_span_hours", defaults.time_span_hours),
            data_format=data.get("format", defaults.data_format),
            window_minutes=features.get("window_minutes", defaults.window_minutes),
            temporal=TemporalConfig(**options(features, "temporal", defaults.temporal)),
            sequential=SequentialConfig(**sequential),
            graph=GraphConfig(**options(features, "graph", defaults.graph)),
            isolation_forest=IsolationForestConfig(
                **options(models, "isolation_forest", defaults.isolation_forest)
            ),
            lstm_ae=LSTMAEConfig(**options(models, "lstm_ae", defaults.lstm_ae)),
            gmm=GMMConfig(**options(models, "gmm", defaults.gmm)),
            test_size=training.get("test_size", defaults.test_size),
            val_size=training.get("val_size", defaults.val_size),
            precision_at_k=evaluation.get("precision_at_k", defaults.precision_at_k),
        )


def read_events(path: Path) -> pd.DataFrame:
    """Load a file or a directory containing a single supported snapshot."""
    if path.is_dir():
        candidates = sorted(
            child
            for child in path.iterdir()
            if child.is_file() and child.suffix.lower() in {".parquet", ".csv"}
        )
        if len(candidates) != 1:
            raise ValueError(
                f"Specify a single CSV or Parquet file in {path} ({len(candidates)} found)."
            )
        path = candidates[0]
    if not path.is_file():
        raise ValueError(f"Data file not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported data file: {path}")


class AnomalyDetectionPipeline:
    """Fit on training identities, choose thresholds on validation, report held-out windows."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.data = pd.DataFrame()
        self.windows = pd.DataFrame()
        self.features: dict[str, pd.DataFrame] = {}
        self.feature_names: list[str] = []
        self.graph_columns: list[str] = []
        self.fused_features = np.empty((0, 0))
        self.lstm_sequences = np.empty((0, 0, 0))
        self.labels = np.array([], dtype=int)
        self.models: dict[str, Model] = {}
        self.thresholds: dict[str, float] = {}
        self.validation_ap: dict[str, float] = {}
        self.results: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.split_users: dict[str, list[str]] = {}
        self.error_analysis: ErrorAnalysisResult | None = None
        self.temporal = TemporalFeatureExtractor(self.config.temporal)
        self.sequential = SequentialFeatureExtractor(self.config.sequential)
        self.graph = GraphFeatureExtractor(self.config.graph)

    def run(
        self, data_path: str | Path | None = None, *, baseline_only: bool = False
    ) -> dict[str, Any]:
        self.train(data_path, baseline_only=baseline_only)
        return self.evaluate()

    def train(self, data_path: str | Path | None = None, *, baseline_only: bool = False) -> None:
        self._stage_data(data_path)
        self._split()
        self._stage_features()
        self._stage_fusion()
        self._stage_training(baseline_only=baseline_only)

    def _stage_data(self, data_path: str | Path | None) -> None:
        start = time.perf_counter()
        config = self.config
        if data_path is None:
            raw = demo_events(
                config.n_events,
                config.attack_ratio,
                config.users,
                config.seed,
                config.time_span_hours,
                config.window_minutes,
            )
        else:
            raw = read_events(Path(data_path))
        self._prepare_windows(raw)
        self.timings["data"] = time.perf_counter() - start

    def _prepare_windows(self, raw: pd.DataFrame) -> None:
        required = {"timestamp", "user", "event_id", "label"}
        if raw.empty or not required.issubset(raw.columns):
            raise ValueError(f"Expected nonempty data with columns {', '.join(sorted(required))}.")
        data = raw.copy()
        users = data["user"].astype("string").str.strip()
        if users.isna().any() or users.eq("").any():
            raise ValueError("Every event needs a nonempty user identity.")
        data["user"] = users.astype(str)
        data["timestamp"] = pd.to_datetime(
            data["timestamp"], utc=True, format="mixed"
        ).dt.tz_convert(None)
        event_ids = pd.to_numeric(data["event_id"])
        if data["timestamp"].isna().any() or event_ids.isna().any() or (event_ids % 1 != 0).any():
            raise ValueError("Every event needs a valid timestamp and an integer event ID.")
        data["event_id"] = event_ids.astype(int)
        labels = data["label"].astype("string").str.strip().str.lower()
        if not labels.isin({"normal", "benign", "anomaly", "attack"}).all():
            raise ValueError("Use benign/normal and anomaly/attack as event labels.")
        data["label"] = labels.where(labels.isin({"anomaly", "attack"}), "benign")
        data["normal"] = data["label"].eq("benign").astype(int)
        data["window_start"] = data["timestamp"].dt.floor(f"{self.config.window_minutes}min")
        for field_name in ("scenario", "mitre_technique"):
            if field_name not in data:
                data[field_name] = ""
            data[field_name] = data[field_name].replace("", None)
        for field_name in (
            "process_guid",
            "parent_process_guid",
            "image",
            "command_line",
            "destination_ip",
            "destination_port",
            "target_filename",
        ):
            if field_name not in data:
                data[field_name] = None

        data = data.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
        data["window_id"] = data.groupby(["user", "window_start"], sort=True).ngroup()
        self.data = data
        self.windows = data.groupby("window_id", sort=True).agg(
            user=("user", "first"),
            timestamp=("window_start", "first"),
            normal=("normal", "min"),
            event_count=("event_id", "size"),
            scenario=("scenario", "first"),
            mitre_technique=("mitre_technique", "first"),
        )
        self.windows["label"] = np.where(self.windows["normal"].eq(1), "benign", "anomaly")
        self.labels = self.windows["normal"].to_numpy(dtype=int)

    def _split(self) -> None:
        users = self.windows["user"].to_numpy()
        config = self.config
        if not 0 < config.test_size < 1 or not 0 < config.val_size < 1 - config.test_size:
            raise ValueError("Provide positive validation and test fractions with sum below one.")
        if len(set(users)) < 3:
            raise ValueError(
                "At least three distinct users are required for train, validation and test."
            )
        positions = np.arange(len(users))
        train_val, test = next(
            GroupShuffleSplit(
                n_splits=1, test_size=config.test_size, random_state=config.seed
            ).split(positions, groups=users)
        )
        trn_index, val_index = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=config.val_size / (1 - config.test_size),
                random_state=config.seed + 1,
            ).split(train_val, groups=users[train_val])
        )
        partitions = {
            "train": train_val[trn_index],
            "validation": train_val[val_index],
            "test": test,
        }
        self.split_users = {name: sorted(set(users[index])) for name, index in partitions.items()}
        self.windows["split"] = self.windows["user"].map(
            {user: split for split, identities in self.split_users.items() for user in identities}
        )

    def _feature_input(self) -> pd.DataFrame:
        metadata = ["user", "normal", "label", "scenario", "mitre_technique", "window_start"]
        return self.data.drop(columns=metadata).rename(columns={"window_id": "user"})

    def _stage_features(self, *, fit: bool = True) -> None:
        start = time.perf_counter()
        events = self._feature_input()
        if fit:
            fit_windows = self.windows.index[
                self.windows["split"].eq("train") & self.windows["normal"].eq(1)
            ]
            if len(fit_windows) < 2:
                raise ValueError("The training split needs at least two normal windows.")
            fit_events = events[events["user"].isin(fit_windows)]
            self.temporal.fit(fit_events)
            self.sequential.fit(fit_events)
            self.graph.fit(fit_events)
        self.features = {
            "temporal": self.temporal.transform(events),
            "sequential": self.sequential.transform(events),
            "graph": self.graph.transform(events),
        }
        sequence_order = pd.Index(self.features["sequential"]["user"])
        positions = sequence_order.get_indexer(self.windows.index)
        if (positions < 0).any():
            raise RuntimeError("Sequential features did not cover every window.")
        encoded = self.sequential.lstm_sequences_[positions]
        self.lstm_sequences = np.eye(len(self.sequential.event_id_vocab) + 2, dtype=np.float32)[
            encoded
        ]
        self.lstm_sequences[:, :, 0] = 0
        self.timings["features"] = time.perf_counter() - start

    def _stage_fusion(self) -> None:
        views = []
        for name, frame in self.features.items():
            keyed = frame.set_index("user", verify_integrity=True)
            if set(keyed.index) != set(self.windows.index):
                raise RuntimeError(f"{name} features did not cover every window.")
            keyed = keyed.reindex(self.windows.index).add_prefix(f"{name}__")
            views.append(keyed)
        fused = pd.concat(views, axis=1)
        self.feature_names = fused.columns.tolist()
        self.graph_columns = views[-1].columns.tolist()
        self.fused_features = np.nan_to_num(
            fused.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0
        )

    def _select(self, split: str, *, normal_only: bool = False) -> np.ndarray:
        mask = self.windows["split"].eq(split)
        if normal_only:
            mask &= self.windows["normal"].eq(1)
        return np.flatnonzero(mask.to_numpy())

    def _model_input(self, name: str, indices: np.ndarray) -> np.ndarray:
        if name == "lstm_ae":
            return self.lstm_sequences[indices]
        if name == "isolation_forest_no_graph":
            no_graph = len(self.feature_names) - len(self.graph_columns)
            return self.fused_features[indices, :no_graph]
        return self.fused_features[indices]

    def _stage_training(self, *, baseline_only: bool = False) -> None:
        start = time.perf_counter()
        self.models.clear()
        self.thresholds.clear()
        self.validation_ap.clear()
        train = self._select("train", normal_only=True)
        val = self._select("validation")
        val_normal = self._select("validation", normal_only=True)
        config = self.config

        for name in ("isolation_forest", "isolation_forest_no_graph"):
            model = IsolationForestModel(config.isolation_forest)
            inputs = self._model_input(name, train)
            model.fit(inputs, self.feature_names[: inputs.shape[1]])
            self.models[name] = model
        if not baseline_only:
            if len(train) < config.gmm.n_components:
                raise ValueError(
                    "GMM requires at least as many normal windows as mixture components."
                )
            gaussian = GMMModel(config.gmm)
            gaussian.fit(self._model_input("gmm", train), self.feature_names)
            self.models["gmm"] = gaussian
            devices = (
                [torch.device(config.lstm_ae.device)]
                if torch.cuda.is_available() and config.lstm_ae.device.startswith("cuda")
                else []
            )
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config.seed)
                lstm = LSTMAutoencoderModel(config.lstm_ae)
                lstm.fit(
                    self._model_input("lstm_ae", train),
                    self._model_input("lstm_ae", val_normal) if len(val_normal) else None,
                    verbose=False,
                )
            self.models["lstm_ae"] = lstm

        for name, model in self.models.items():
            scores = model.anomaly_score(self._model_input(name, val))
            labels = self.labels[val]
            if len(np.unique(labels)) == 2:
                threshold, _ = find_optimal_threshold(labels, scores)
            else:
                calibration = scores[labels == 1]
                if not len(calibration):
                    raise ValueError("The validation split needs normal windows for calibration.")
                threshold = float(np.quantile(calibration, 0.95))
            predictions = (scores < threshold).astype(int)
            self.thresholds[name] = threshold
            metrics = compute_all_metrics(labels, predictions, scores, threshold=threshold)
            self.validation_ap[name] = metrics.pr_auc
        self.timings["train"] = time.perf_counter() - start

    def evaluate(self, data_path: str | Path | None = None) -> dict[str, Any]:
        if data_path is not None:
            self._stage_data(data_path)
            assignments = {
                user: split for split, users in self.split_users.items() for user in users
            }
            known = self.windows["user"].isin(assignments)
            if known.any():
                self.windows["split"] = self.windows["user"].map(assignments).fillna("other")
            else:
                self.windows["split"] = "test"
            self._stage_features(fit=False)
            self._stage_fusion()
        if not self.models:
            raise ValueError("Train or load a model bundle before evaluating.")
        indices = self._select("test")
        if not len(indices):
            raise ValueError("No held-out test windows were found in the input.")
        self._stage_evaluation(indices)
        self._stage_error_analysis()
        return self.results

    def score_windows(self, name: str, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = self._model_input(name, indices)
        score = self.models[name].anomaly_score
        score(values[:1])
        scores = np.empty(len(indices))
        latencies = np.empty(len(indices))
        for index, value in enumerate(values):
            start = time.perf_counter_ns()
            scores[index] = score(value[None, ...])[0]
            latencies[index] = (time.perf_counter_ns() - start) / 1e6
        return scores, latencies

    def _stage_evaluation(self, indices: np.ndarray | None = None) -> None:
        if indices is None:
            indices = self._select("test")
        y_test = self.labels[indices]
        model_results = {}
        rows = []
        predictions = []
        test_windows = self.windows.iloc[indices].copy()
        k_values = sorted({20, *self.config.precision_at_k})

        for name, _ in self.models.items():
            scores, latencies = self.score_windows(name, indices)
            threshold = self.thresholds[name]
            y_pred = (scores < threshold).astype(int)
            metrics = compute_all_metrics(y_test, y_pred, scores, latencies, threshold=threshold)
            precision_at_k = compute_precision_at_k(y_test, scores, k_values)
            ranking = np.argsort(-scores, kind="stable")
            count = min(20, len(ranking))
            rows.append(
                {
                    "model": name,
                    **metrics.to_dict(),
                    "validation_ap": self.validation_ap[name],
                    **{f"precision_at_{k}": value for k, value in precision_at_k.items()},
                    "anomalies_in_top_20": int(np.count_nonzero(y_test[ranking[:count]] == 0)),
                    "top_20_count": count,
                }
            )
            model_results[name] = {
                "y_pred": y_pred,
                "y_scores": scores,
                "latencies": latencies,
                "metrics": metrics,
            }
            output = test_windows.iloc[ranking].copy()
            output["model"] = name
            output["rank"] = np.arange(1, len(ranking) + 1)
            output["anomaly_score"] = scores[ranking]
            output["is_anomaly"] = 1 - y_test[ranking]
            output["alert"] = 1 - y_pred[ranking]
            predictions.append(output.drop(columns="normal"))

        models = [name for name in model_results if name != "isolation_forest_no_graph"]
        best_model = max(
            models,
            key=lambda name: self.validation_ap[name]
            if np.isfinite(self.validation_ap[name])
            else -1.0,
        )
        self.results = {
            "comparison": pd.DataFrame(rows),
            "model_results": model_results,
            "test_set": {
                "y_test": y_test,
                "windows": test_windows,
                "users": test_windows["user"].to_numpy(),
            },
            "predictions": pd.concat(predictions),
            "best_model": best_model,
            "timings": self.timings,
        }

    def _stage_error_analysis(self) -> None:
        best = self.results["model_results"][self.results["best_model"]]
        test = self.results["test_set"]
        self.error_analysis = analyze_errors(
            test["windows"], test["y_test"], best["y_pred"], best["y_scores"]
        )

    def save_models(self, output_dir: str | Path) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            model.save(str(output / MODEL_FILES[name]))
        joblib.dump(
            {
                "config": self.config,
                "extractors": (self.temporal, self.sequential, self.graph),
                "thresholds": self.thresholds,
                "validation_ap": self.validation_ap,
                "split_users": self.split_users,
                "model_names": list(self.models),
            },
            output / "preprocessing.pkl",
        )

    def load_models(self, input_dir: str | Path) -> None:
        directory = Path(input_dir)
        bundle = directory / "preprocessing.pkl"
        if not bundle.is_file():
            raise ValueError(f"Missing trained bundle: {bundle}")
        metadata = joblib.load(bundle)
        self.config = metadata["config"]
        self.temporal, self.sequential, self.graph = metadata["extractors"]
        self.thresholds = metadata["thresholds"]
        self.validation_ap = metadata["validation_ap"]
        self.split_users = metadata["split_users"]
        loaders = {
            "isolation_forest": IsolationForestModel,
            "isolation_forest_no_graph": IsolationForestModel,
            "gmm": GMMModel,
            "lstm_ae": LSTMAutoencoderModel,
        }
        self.models = {
            name: loaders[name].load(str(directory / MODEL_FILES[name]))
            for name in metadata["model_names"]
        }

    def save_results(self, output_dir: str | Path, *, include_models: bool = True) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.results["comparison"].to_csv(output / "model_comparison.csv", index=False)
        self.results["predictions"].to_csv(output / "predictions.csv", index_label="window_id")
        self.windows.to_csv(output / "window_manifest.csv", index_label="window_id")
        test = self.results["test_set"]["y_test"]
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "seed": self.config.seed,
                    "window_minutes": self.config.window_minutes,
                    "events": len(self.data),
                    "windows": len(self.windows),
                    "test_windows": len(test),
                    "test_anomalies": int(np.count_nonzero(test == 0)),
                    "users_by_split": self.windows.groupby("split")["user"].nunique().to_dict(),
                    "windows_by_split": self.windows.groupby("split").size().to_dict(),
                    "best_validation_model": self.results["best_model"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (output / "pipeline_config.yaml").write_text(
            yaml.safe_dump(asdict(self.config)), encoding="utf-8"
        )
        if self.error_analysis is not None:
            self.error_analysis.false_positives.to_csv(output / "false_positives.csv", index=False)
            self.error_analysis.false_negatives.to_csv(output / "false_negatives.csv", index=False)
        if include_models:
            self.save_models(output)

    def load_results(self, input_dir: str | Path) -> None:
        self.load_models(input_dir)
        self.results["comparison"] = pd.read_csv(Path(input_dir) / "model_comparison.csv")


def run_pipeline(
    config: PipelineConfig | None = None, data_path: str | Path | None = None
) -> dict[str, Any]:
    return AnomalyDetectionPipeline(config).run(data_path)
