"""Summarize results/experiments.csv into a table and a comparison plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOG = RESULTS / "experiments.csv"


def main():
    if not LOG.exists():
        print("no experiments.csv yet")
        return
    df = pd.read_csv(LOG)
    df = df[~df["name"].str.startswith("smoke")].drop_duplicates("name", keep="last")
    if df.empty:
        print("no non-smoke experiments yet")
        return

    cols = ["name", "model", "params_m", "trainable_m", "augment", "freeze", "small_stem",
            "best_epoch", "val_acc", "test_acc", "test_macro_f1", "test_concept_acc", "time_s"]
    table = df[cols].sort_values("test_acc", ascending=False)
    print(table.to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "summary.csv", index=False)

    plot_df = table.sort_values("test_acc")
    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(plot_df) + 1)))
    bars = ax.barh(plot_df["name"], plot_df["test_acc"], color="#3b7dd8")
    for b, v in zip(bars, plot_df["test_acc"]):
        ax.text(b.get_width() + 0.001, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
    lo = max(0.0, plot_df["test_acc"].min() - 0.01)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("test accuracy")
    ax.set_title("Sign Language MNIST — test accuracy by experiment")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    (RESULTS / "plots").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "plots" / "summary.png", dpi=140)
    print(f"summary -> {RESULTS / 'summary.csv'}, {RESULTS / 'plots' / 'summary.png'}")


if __name__ == "__main__":
    main()
