"""Render the reproducible comparison figure from saved evaluation outputs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

MODELS = {
    "isolation_forest": ("Isolation Forest", "#195caa"),
    "gmm": ("GMM", "#127c68"),
    "lstm_ae": ("LSTM autoencoder", "#8e44a1"),
    "isolation_forest_no_graph": ("Isolation Forest · no graph", "#697386"),
}


def plot_comparison(report: Path, destination: Path) -> None:
    """Plot precision–recall and true anomalies in the first 20 alerts."""
    comparison = pd.read_csv(report / "model_comparison.csv").set_index("model")
    predictions = pd.read_csv(report / "predictions.csv")
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    total = summary["test_windows"]
    actual_anomalies = summary["test_anomalies"]
    if not 0 < actual_anomalies < total:
        raise ValueError("A precision–recall chart requires both classes in the test set.")

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#142943",
            "axes.labelcolor": "#304861",
            "xtick.color": "#475c75",
            "ytick.color": "#475c75",
            "axes.edgecolor": "#cbd7e3",
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    ):
        fig, (curves, bars) = plt.subplots(1, 2, figsize=(11.8, 4.7), width_ratios=(1.3, 1))
        fig.patch.set_facecolor("#f8fbfd")
        fig.subplots_adjust(left=0.085, right=0.97, bottom=0.15, top=0.74, wspace=0.37)
        fig.text(0.085, 0.91, "Sysmon anomaly detection", fontsize=21, fontweight="bold")
        fig.text(
            0.085,
            0.847,
            f"Synthetic benchmark · {total} held-out windows · {actual_anomalies} anomalies",
            fontsize=11,
            color="#475c75",
        )
        ordered = [name for name in MODELS if name in comparison.index]
        for name in ordered:
            label, color = MODELS[name]
            rows = predictions[predictions["model"] == name]
            precision, recall, _ = precision_recall_curve(rows["is_anomaly"], rows["anomaly_score"])
            linestyle = "--" if name.endswith("_no_graph") else "-"
            ap = comparison.loc[name, "pr_auc"]
            curves.step(
                recall,
                precision,
                where="post",
                color=color,
                linewidth=1.9,
                linestyle=linestyle,
                label=f"{label} (AP {ap:.2f})",
            )

        prevalence = actual_anomalies / total
        curves.axhline(
            prevalence,
            color="#a3aab7",
            linestyle=":",
            linewidth=1.6,
            label=f"Test prevalence ({prevalence:.2f})",
        )
        curves.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
        curves.set_title("Precision–recall on the test set", loc="left", pad=12, fontweight="bold")
        curves.grid(alpha=0.18)
        curves.legend(loc="upper right", fontsize=7.6, frameon=False)

        names = [MODELS[name][0].replace(" · no graph", "\n(no graph)") for name in ordered]
        counts = [int(comparison.loc[name, "anomalies_in_top_20"]) for name in ordered]
        colors = [MODELS[name][1] for name in ordered]
        bars.barh(names, counts, color=colors, height=0.50)
        bars.invert_yaxis()
        bars.set(xlim=(0, 22), xlabel="True anomalous windows")
        bars.set_xticks([0, 5, 10, 15, 20])
        bars.set_title("Anomalies in the top 20 alerts", loc="left", pad=12, fontweight="bold")
        bars.grid(axis="x", alpha=0.18)
        bars.set_axisbelow(True)
        for index, count in enumerate(counts):
            denominator = int(comparison.loc[ordered[index], "top_20_count"])
            bars.text(count + 0.45, index, f"{count}/{denominator}", va="center", fontweight="bold")

        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=170, facecolor=fig.get_facecolor())
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a Sysmon results figure.")
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_comparison(args.report, args.output)


if __name__ == "__main__":
    main()
