#!/usr/bin/env python3
"""Publication figures drawn from the finished result tables.

These charts are original. They are not copied from another paper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "figures" / "paper"
NETWORKS = {
    "cnn",
    "cnn2d_lstm",
    "bilstm",
    "mlp_matched_to_cnn",
    "unilstm_matched_to_cnn2d_lstm",
}
PRETTY = {
    "cnn": "CNN",
    "cnn2d_lstm": "CNN-LSTM",
    "bilstm": "BiLSTM",
    "mlp_matched_to_cnn": "MLP",
    "unilstm_matched_to_cnn2d_lstm": "UniLSTM",
    "oil_gas_ratio": "Oil/gas ratio",
    "persistence": "Persistence",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "pso": "PSO",
    "random": "Random",
    "optuna_tpe": "Optuna",
    "fixed_default": "Fixed default",
}
BLUE = "#1f4e79"
TEAL = "#2a6f6f"
GOLD = "#c4a35a"


def _name(value: str) -> str:
    return PRETTY.get(str(value), str(value))


def _best_network(summary: pd.DataFrame, info: str) -> pd.Series:
    block = summary.loc[(summary["information_set"] == info) & (summary["model"].isin(NETWORKS))]
    return block.sort_values("macro_wape").iloc[0]


def _reference_row(summary: pd.DataFrame, info: str) -> pd.Series:
    block = summary.loc[(summary["information_set"] == info) & (~summary["model"].isin(NETWORKS))]
    return block.sort_values("macro_wape").iloc[0]


def reference_versus_network(summary: pd.DataFrame, path: Path) -> None:
    sets = [name for name in ["A0", "A2", "P", "B"] if name in set(summary["information_set"])]
    labels, reference, network, net_names = [], [], [], []
    for info in sets:
        ref = _reference_row(summary, info)
        net = _best_network(summary, info)
        labels.append(info)
        reference.append(float(ref["macro_wape"]))
        network.append(float(net["macro_wape"]))
        net_names.append(_name(net["model"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, reference, width, color=BLUE, label="Fold-chosen reference")
    ax.bar(x + width / 2, network, width, color=GOLD, label="Best network at fixed defaults")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Validation macro WAPE")
    ax.set_title("The reference is lower on every information set")
    for i, name in enumerate(net_names):
        ax.text(x[i] + width / 2, network[i], name, ha="center", va="bottom", fontsize=8)
    ax.legend(frameon=False)
    ax.set_ylim(0, max(network + reference) * 1.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def tuner_bars(q2: pd.DataFrame, path: Path) -> None:
    methods = ["fixed_default", "pso", "random", "optuna_tpe"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=False)
    for ax, info in zip(axes, ["A1", "P"]):
        block = q2.loc[q2["information_set"] == info]
        x = np.arange(len(methods))
        width = 0.36
        for offset, model, color in ((-width / 2, "cnn2d_lstm", BLUE), (width / 2, "xgboost", TEAL)):
            vals, err = [], []
            for method in methods:
                row = block.loc[(block["model"] == model) & (block["method"] == method)].iloc[0]
                vals.append(float(row["val_wape_mean"]))
                err.append(float(row["val_wape_std"]))
            ax.bar(x + offset, vals, width, yerr=err, color=color, label=_name(model), capsize=2)
        ax.set_xticks(x, [_name(m) for m in methods], rotation=15, ha="right")
        ax.set_title(f"Set {info}")
        ax.set_ylabel("Validation macro WAPE")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Same budget of 12 evaluations. Error bars are the sample standard deviation.")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def validation_and_test(q1_err: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    sets = [name for name in ["A0", "A2", "P", "B"] if name in set(summary["information_set"])]
    rows = []
    for info in sets:
        ref = _reference_row(summary, info)
        net = _best_network(summary, info)
        for role, model in (("Reference", ref["model"]), ("Best network", net["model"])):
            for split in ("validation", "test"):
                hit = q1_err.loc[
                    (q1_err["information_set"] == info) & (q1_err["model"] == model) & (q1_err["split"] == split)
                ]
                if hit.empty:
                    continue
                rows.append((info, role, split, float(hit.iloc[0]["MAE"])))
    frame = pd.DataFrame(rows, columns=["set", "role", "split", "mae"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [2.4, 1]})
    panels = [
        (axes[0], [name for name in sets if name != "B"], "Sm³/day"),
        (axes[1], [name for name in sets if name == "B"], "Sm³/hour"),
    ]
    series = [
        ("Reference", "validation", BLUE, "Reference, validation"),
        ("Reference", "test", "#8eafc9", "Reference, locked test"),
        ("Best network", "validation", TEAL, "Best network, validation"),
        ("Best network", "test", "#9bbfbf", "Best network, locked test"),
    ]
    width = 0.18
    for ax, names, unit in panels:
        x = np.arange(len(names))
        for index, (role, split, color, label) in enumerate(series):
            vals = []
            for info in names:
                part = frame.loc[
                    (frame["set"] == info) & (frame["role"] == role) & (frame["split"] == split)
                ]
                vals.append(float(part.iloc[0]["mae"]))
            ax.bar(x + (index - 1.5) * width, vals, width, color=color, label=label)
        ax.set_xticks(x, names, fontsize=10)
        ax.set_ylabel(f"MAE ({unit})")
        ax.set_xlim(-0.5, len(names) - 0.5)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Scored after selection. The test block did not choose the model.")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    summary = pd.read_csv(ROOT / "outputs" / "stage2" / "q1" / "summary.csv")
    q2 = pd.read_csv(ROOT / "outputs" / "stage2" / "q2" / "summary.csv")
    q1_err = pd.read_csv(ROOT / "outputs" / "stage2" / "q1" / "error_metrics.csv")
    reference_versus_network(summary, OUT / "reference_vs_network.png")
    tuner_bars(q2, OUT / "tuner_bars.png")
    validation_and_test(q1_err, summary, OUT / "validation_and_test_mae.png")
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
