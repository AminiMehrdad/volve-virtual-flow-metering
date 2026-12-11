#!/usr/bin/env python3
"""Linear regression, XGBoost, and the linear-plus-tree hybrid.

All three are fit on training rows only. The hybrid's second linear model
sees out-of-fold predictions from expanding training folds, not validation
and not test. Test is scored after the fit and is not used to choose a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.model_images import PRIMARY_ARM, build_tensors, fit_imaging, load_panel_for_models
from src.models.linear_xgb import LinearXGBConfig, LinearXGBoostLinear
from src.train.metric_policy import macro_wape, split_error_row
from src.train.stage1b import window_matrix
from src.utils.io import require_git_state

OUT = ROOT / "outputs" / "classical"


def _tree(seed: int = 0) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=1,
    )


def _scores(name: str, view: str, batches: dict, preds: dict) -> list[dict]:
    rows = []
    for split, batch in batches.items():
        rows.append(split_error_row("classical", f"t0_core/{view}", name, split, batch.y_oil, preds[split]))
        rows[-1]["macro_wape"] = macro_wape(batch.y_oil, preds[split], batch.wells)
    return rows


def _fit_plain(kind: str, train_x, train_y, matrices: dict) -> dict:
    model = LinearRegression() if kind == "linear" else _tree()
    model.fit(train_x, train_y)
    return {split: np.asarray(model.predict(block), dtype=float).ravel() for split, block in matrices.items()}


def _fit_hybrid(train_x, train_y, train_dates, matrices: dict) -> dict:
    model = LinearXGBoostLinear(LinearXGBConfig())
    model.fit(train_x, train_y, train_dates)
    return {split: np.asarray(model.predict(block), dtype=float).ravel() for split, block in matrices.items()}


def _figure(frame: pd.DataFrame, path: Path) -> None:
    val = frame.loc[frame["split"] == "validation"].copy()
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    labels = [f"{row.model}\n{row.information_set.split('/')[-1]}" for row in val.itertuples(index=False)]
    ax.bar(np.arange(len(val)), val["macro_wape"], color="#1f4e79")
    ax.set_xticks(np.arange(len(val)), labels, rotation=20, ha="right")
    ax.set_ylabel("validation macro WAPE")
    ax.set_title("Linear, XGBoost, and the hybrid stack (sensor-only)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    require_git_state()
    panel = load_panel_for_models()
    spec = fit_imaging(panel, PRIMARY_ARM)
    batches = {split: build_tensors(panel, spec, split, target_mode="oil") for split in ("train", "val", "test")}
    day = {split: batch.tabular for split, batch in batches.items()}
    window = {split: window_matrix(batch) for split, batch in batches.items()}
    jobs = {
        ("linear", "day"): _fit_plain("linear", day["train"], batches["train"].y_oil, day),
        ("xgboost", "day"): _fit_plain("xgboost", day["train"], batches["train"].y_oil, day),
        ("linear", "window"): _fit_plain("linear", window["train"], batches["train"].y_oil, window),
        ("xgboost", "window"): _fit_plain("xgboost", window["train"], batches["train"].y_oil, window),
        ("hybrid_linear_xgboost", "window"): _fit_hybrid(
            window["train"], batches["train"].y_oil, batches["train"].dates, window
        ),
    }
    rows = []
    for (name, view), preds in jobs.items():
        rows.extend(_scores(name, view, batches, preds))
        print(name, view, "val WAPE", rows[-2]["macro_wape"], flush=True)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "error_metrics.csv", index=False)
    _figure(frame, OUT / "linear_xgboost_hybrid.png")
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
