"""Command-line entry points for the Sysmon experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch
from yaml import YAMLError

from .data.demo import demo_events, write_demo
from .pipeline import AnomalyDetectionPipeline, PipelineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare anomaly detectors on Sysmon windows.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Write a synthetic event snapshot")
    generate.add_argument("--output", type=Path, default=Path("data/raw"))
    generate.add_argument("--events", type=int, default=12_000)
    generate.add_argument("--anomaly-ratio", "--attack-ratio", type=float, default=0.18)
    generate.add_argument("--users", type=int, default=60)
    generate.add_argument(
        "--benign-users", type=int, help="Optional count of normal-only identities"
    )
    generate.add_argument("--attack-users", type=int, help="Optional count of mixed identities")
    generate.add_argument("--time-span", type=int, default=24)
    generate.add_argument("--window-minutes", type=int, default=5)
    generate.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    generate.add_argument("--seed", type=int, default=42)

    run = subparsers.add_parser("run", help="Train, evaluate and write reports")
    train = subparsers.add_parser("train", help="Train and save a model bundle")
    for command, destination in [(run, "results/demo"), (train, "models")]:
        command.add_argument("--config", type=Path)
        command.add_argument("--seed", type=int, help="Override the experiment seed")
        command.add_argument("--data", type=Path, required=command is train)
        command.add_argument("--output", type=Path, default=Path(destination))
        command.add_argument(
            "--baseline-only", action="store_true", help="Run Isolation Forest only"
        )

    evaluate = subparsers.add_parser("eval", help="Evaluate an existing bundle")
    evaluate.add_argument(
        "--config", type=Path, help="Optional experiment config used to check window size"
    )
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--models", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, default=Path("results/eval"))

    benchmark = subparsers.add_parser(
        "benchmark", help="Measure per-window score latency on held-out data"
    )
    benchmark.add_argument(
        "--config", type=Path, help="Optional experiment config used to check window size"
    )
    benchmark.add_argument("--models", type=Path, required=True)
    benchmark.add_argument("--data", type=Path, required=True)
    benchmark.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    try:
        if args.command == "generate":
            legacy_counts = args.benign_users is not None or args.attack_users is not None
            users = (
                (args.benign_users or 0) + (args.attack_users or 0) if legacy_counts else args.users
            )
            mixed_users = (args.attack_users or 0) if legacy_counts else None
            events = demo_events(
                args.events,
                args.anomaly_ratio,
                users,
                args.seed,
                args.time_span,
                args.window_minutes,
                mixed_users,
            )
            print(f"{len(events)} events -> {write_demo(events, args.output, args.format)}")
            return

        torch.set_num_threads(1)
        configured = PipelineConfig.from_yaml(args.config) if args.config else PipelineConfig()
        pipeline = AnomalyDetectionPipeline(configured)
        if args.command in {"run", "train"}:
            if args.seed is not None:
                pipeline.config.seed = args.seed
            pipeline.train(args.data, baseline_only=args.baseline_only)
            if args.command == "train":
                pipeline.save_models(args.output)
                print(f"Models and preprocessing -> {args.output}")
                return
            pipeline.evaluate()
            pipeline.save_results(args.output)
        else:
            pipeline.load_models(args.models)
            if args.config and configured.window_minutes != pipeline.config.window_minutes:
                raise ValueError("Window size differs from the saved bundle.")
            pipeline.evaluate(args.data)
            if args.command == "benchmark":
                if args.iterations <= 0:
                    raise ValueError("Use at least one benchmark iteration.")
                indices = np.flatnonzero(pipeline.windows["split"].eq("test").to_numpy())
                for name in pipeline.models:
                    timings = np.concatenate(
                        [pipeline.score_windows(name, indices)[1] for _ in range(args.iterations)]
                    )
                    print(f"{name:24} p95 {np.percentile(timings, 95):.3f} ms/window")
                return
            pipeline.save_results(args.output, include_models=False)

        columns = ["model", "roc_auc", "pr_auc", "f1", "anomalies_in_top_20", "top_20_count"]
        print(pipeline.results["comparison"][columns].round(3).to_string(index=False))
        print(f"Report -> {args.output / 'model_comparison.csv'}")
    except (OSError, KeyError, ValueError, YAMLError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
