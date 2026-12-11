#!/usr/bin/env python3
"""Save the table-to-image figures used by the convolutional models.

The layout is fit on training rows only. A square is an encoding of the
sensor window, not a map of the reservoir. Test rows are not used to
choose the feature order.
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

from src.data.model_images import build_tensors, fit_imaging, load_panel_for_models
from src.utils.io import require_git_state

OUT = ROOT / "outputs" / "figures" / "tab2img"


def _labels(arrangement: list[str], side: int) -> list[str]:
    labels = list(arrangement) + ["pad"] * (side * side - len(arrangement))
    return [name.replace("AVG_", "").replace("_", "\n") for name in labels]


def _pick(batch, n: int = 4) -> list[int]:
    chosen = []
    seen = set()
    for i, well in enumerate(batch.wells):
        if well in seen:
            continue
        seen.add(str(well))
        chosen.append(i)
        if len(chosen) == n:
            break
    return chosen


def _one_day(batch, index: int, labels: list[str], path: Path) -> None:
    image = batch.cnn_images[index, 0]
    side = image.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    axes[0].axis("off")
    axes[0].set_title("One operating day, after the training scaler")
    cell = []
    flat = image.reshape(-1)
    for name, value in zip(labels, flat):
        cell.append([name.replace("\n", " "), f"{value:.2f}"])
    table = axes[0].table(cellText=cell, colLabels=["feature", "scaled value"], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.15)
    axes[1].imshow(image, cmap="viridis")
    axes[1].set_title("Same day as a square image")
    for k, name in enumerate(labels):
        r, c = divmod(k, side)
        axes[1].text(c, r, name, ha="center", va="center", color="white", fontsize=7)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    well = str(batch.wells[index]).replace("NO 15/9-", "")
    day = pd.Timestamp(batch.dates[index]).date()
    fig.suptitle(f"{well} on {day}. Neighboring cells are an encoding, not a reservoir map.")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _sequence(batch, index: int, path: Path) -> None:
    frames = batch.sequence_images[index, :, 0]
    n = frames.shape[0]
    fig, axes = plt.subplots(1, n, figsize=(14, 1.8))
    lo, hi = float(frames.min()), float(frames.max())
    for t, ax in enumerate(axes):
        ax.imshow(frames[t], cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(f"t-{n - 1 - t}" if t < n - 1 else "today", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    well = str(batch.wells[index]).replace("NO 15/9-", "")
    day = pd.Timestamp(batch.dates[index]).date()
    fig.suptitle(f"Ten calendar days for {well}, ending {day}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    require_git_state()
    panel = load_panel_for_models()
    spec = fit_imaging(panel, "t0_core")
    val = build_tensors(panel, spec, "val", target_mode="oil")
    labels = _labels(list(spec.arrangement), spec.side)
    order = pd.DataFrame(
        {
            "position": np.arange(len(spec.arrangement)),
            "feature": spec.arrangement,
            "abs_corr_train": [spec.correlations[name] for name in spec.arrangement],
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    order.to_csv(OUT / "arrangement_train_only.csv", index=False)
    picks = _pick(val)
    if not picks:
        raise SystemExit("No validation windows to draw")
    _one_day(val, picks[0], labels, OUT / "table_to_image.png")
    _sequence(val, picks[0], OUT / "ten_day_image_sequence.png")
    for i, index in enumerate(picks):
        _one_day(val, index, labels, OUT / f"example_{i + 1}.png")
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
