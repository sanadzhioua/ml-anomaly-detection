"""Generate inert, labelled Sysmon-shaped records for a repeatable experiment."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def demo_events(
    n_events: int,
    anomaly_ratio: float,
    users: int,
    seed: int,
    time_span_hours: int,
    window_minutes: int,
    mixed_users: int | None = None,
) -> pd.DataFrame:
    """Build independent identities with normal windows and statistical deviations."""
    if users < 1 or n_events < users * 12 or not 0 <= anomaly_ratio < 1:
        raise ValueError("Provide at least 12 events per identity and an anomaly ratio in [0, 1).")
    if window_minutes < 1 or time_span_hours * 60 // window_minutes < 2:
        raise ValueError("The time span must contain at least two analysis windows.")
    mixed_users = users if mixed_users is None else mixed_users
    if not 0 <= mixed_users <= users:
        raise ValueError("The number of mixed identities must be between zero and the total.")
    if mixed_users == 0 and anomaly_ratio > 0:
        raise ValueError("A positive anomaly ratio requires at least one mixed identity.")

    rng = np.random.default_rng(seed)
    n_slots = time_span_hours * 60 // window_minutes
    slots_per_user = min(n_slots, max(2, n_events // (users * 16)))
    schedule = np.linspace(0, n_slots - 1, slots_per_user, dtype=int)
    windows = [(user, int(slot)) for user in range(users) for slot in schedule]
    mixed = set(rng.choice(users, mixed_users, replace=False).tolist())
    eligible = [index for index, (user, _) in enumerate(windows) if user in mixed]
    anomaly_count = min(round(len(windows) * anomaly_ratio), len(eligible))
    anomalies = set(rng.choice(eligible, anomaly_count, replace=False).tolist())

    patterns = ("bursts", "unusual_sequence", "wide_file_access")
    variants = {index: patterns[index % len(patterns)] for index in sorted(anomalies)}
    weights = rng.uniform(0.55, 1.45, len(windows))
    for index, pattern in variants.items():
        if pattern == "bursts":
            weights[index] *= 1.4
    sizes = 4 + rng.multinomial(n_events - 4 * len(windows), weights / weights.sum())
    event_ids = (1, 3, 5, 7, 11, 22)
    apps = ("editor", "reader", "browser", "monitor")
    base = datetime(2025, 1, 6, tzinfo=UTC)
    records = []

    for index, ((user, slot), size) in enumerate(zip(windows, sizes, strict=True)):
        variant = variants.get(index, "")
        start = base + timedelta(minutes=slot * window_minutes)
        weights = (0.23, 0.16, 0.12, 0.11, 0.23, 0.15)
        if variant == "unusual_sequence" or (not variant and rng.random() < 0.08):
            weights = (0.14, 0.20, 0.10, 0.07, 0.21, 0.28)
        event_types = rng.choice(event_ids, size=size, p=weights)
        event_types[0] = 1
        offsets = np.sort(rng.uniform(0, window_minutes * 60 - 1, size=size))
        if variant == "bursts":
            offsets *= 0.45
        app_count = int(rng.integers(2, 5))
        paths_per_app = 12 if variant == "wide_file_access" else int(rng.integers(3, 10))
        for offset, eid in zip(offsets, event_types, strict=True):
            app = int(rng.integers(app_count))
            process_guid = f"process-{index}-{app}"
            file_name = f"workspace/folder-{app}/item-{rng.integers(paths_per_app)}.txt"
            records.append(
                {
                    "timestamp": start + timedelta(seconds=float(offset)),
                    "user": f"demo-user-{user:03}",
                    "event_id": int(eid),
                    "process_guid": process_guid,
                    "parent_process_guid": f"parent-{index}",
                    "image": f"{apps[app]}.exe",
                    "command_line": apps[app],
                    "destination_ip": f"192.0.2.{int(rng.integers(1, 10))}" if eid == 3 else None,
                    "destination_port": 443 if eid == 3 else None,
                    "query_name": "demo.invalid" if eid == 22 else None,
                    "target_filename": file_name if eid == 11 else None,
                    "label": "anomaly" if variant else "benign",
                    "scenario": variant,
                }
            )
    return (
        pd.DataFrame.from_records(records)
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )


def write_demo(events: pd.DataFrame, output: Path, file_format: str) -> Path:
    """Write a CSV or Parquet snapshot."""
    path = (
        output
        if output.suffix.lower() in {".parquet", ".csv"}
        else output / f"sysmon.{file_format}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        events.to_parquet(path, index=False)
    else:
        events.to_csv(path, index=False)
    return path
