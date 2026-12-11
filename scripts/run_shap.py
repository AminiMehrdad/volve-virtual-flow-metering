#!/usr/bin/env python3
"""SHAP charts for the same-day XGBoost models.

Predictive importance only. Test rows are not fit and not explained.
The comparison figure is the share of mean |SHAP| on the eight base sensors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.physical_a1 import a1_feature_sets, add_physical_a1_features
from src.utils.io import require_git_state

OUT = ROOT / "outputs" / "shap"
PANEL = ROOT / "data" / "processed" / "daily_with_split.csv"
BASE = [
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
]
SAMPLE = 400


def _lags(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["DATEPRD"] = pd.to_datetime(out["DATEPRD"])
    lookup = {
        (str(row.WELL_BORE_CODE), pd.Timestamp(row.DATEPRD).normalize()): float(row.BORE_OIL_VOL)
        for row in out.itertuples(index=False)
    }
    for k in range(1, 11):
        out[f"oil_lag_{k}"] = [
            lookup.get((str(well), pd.Timestamp(day).normalize() - pd.Timedelta(days=k)), np.nan)
            for well, day in zip(out["WELL_BORE_CODE"], out["DATEPRD"])
        ]
    return out


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.map(lambda v: str(v).strip().lower() in {"1", "true", "t", "yes"})


def _eligible(frame: pd.DataFrame) -> pd.DataFrame:
    hours = pd.to_numeric(frame["ON_STREAM_HRS"], errors="coerce")
    oil = pd.to_numeric(frame["BORE_OIL_VOL"], errors="coerce")
    operating = _as_bool(frame["is_operating"]) | (hours > 0)
    keep = operating & hours.le(24.5) & oil.notna() & frame["split"].isin(["train", "val"])
    return frame.loc[keep].copy()


def _xy(frame: pd.DataFrame, columns: list[str], split: str) -> tuple[np.ndarray, np.ndarray]:
    block = frame.loc[frame["split"] == split, columns + ["BORE_OIL_VOL"]].apply(pd.to_numeric, errors="coerce")
    block = block.dropna()
    return block[columns].to_numpy(dtype=float), block["BORE_OIL_VOL"].to_numpy(dtype=float)


def _model(seed: int = 0) -> XGBRegressor:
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


def _booster(model: XGBRegressor):
    booster = model.get_booster()
    config = json.loads(booster.save_config())
    base = config["learner"]["learner_model_param"].get("base_score", "0.5")
    if isinstance(base, str) and base.startswith("["):
        config["learner"]["learner_model_param"]["base_score"] = str(float(base.strip("[]")))
        booster.load_config(json.dumps(config))
    return booster


def _explain(model, x_val: np.ndarray, columns: list[str]) -> pd.DataFrame:
    take = min(SAMPLE, len(x_val))
    rng = np.random.default_rng(0)
    chosen = np.sort(rng.choice(len(x_val), size=take, replace=False))
    sample = x_val[chosen]
    explainer = shap.TreeExplainer(_booster(model))
    values = np.asarray(explainer.shap_values(sample), dtype=float)
    if values.ndim == 3:
        values = values[0]
    return pd.DataFrame(
        {
            "feature": columns,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
            "mean_shap": np.mean(values, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)


def _bar(table: pd.DataFrame, title: str, path: Path) -> None:
    ordered = table.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.32 * len(ordered))))
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color="#1f4e79")
    ax.set_xlabel("mean |SHAP| on the validation sample")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _comparison(tables: dict[str, pd.DataFrame], path: Path) -> pd.DataFrame:
    rows = []
    for name, table in tables.items():
        total = float(table["mean_abs_shap"].sum())
        lookup = dict(zip(table["feature"], table["mean_abs_shap"]))
        for feature in BASE:
            if feature not in lookup:
                continue
            value = float(lookup[feature])
            rows.append(
                {
                    "model": name,
                    "feature": feature,
                    "mean_abs_shap": value,
                    "share": value / total if total else np.nan,
                }
            )
    frame = pd.DataFrame(rows)
    models = list(tables)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    index = np.arange(len(BASE))
    width = 0.8 / max(len(models), 1)
    for i, name in enumerate(models):
        block = frame.loc[frame["model"] == name].set_index("feature").reindex(BASE)
        ax.bar(index + i * width, block["share"].to_numpy(), width=width, label=name)
    ax.set_xticks(index + width * (len(models) - 1) / 2, BASE, rotation=30, ha="right")
    ax.set_ylabel("share of mean |SHAP|")
    ax.set_title("SHAP comparison on the eight sensors (predictive, not causal)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return frame


def main() -> None:
    require_git_state()
    if not PANEL.exists():
        raise SystemExit("Missing data/processed/daily_with_split.csv. Run prepare_data.py and apply_split.py first.")
    raw = pd.read_csv(PANEL)
    raw["is_operating"] = _as_bool(raw["is_operating"])
    featured = _eligible(_lags(add_physical_a1_features(raw)))
    sets = a1_feature_sets()
    columns = {
        "A1_physical_compact": sets["A1_physical_compact"],
        "A1_base_sensors": sets["A1_base_sensors"],
        "A0_gas_water": BASE + ["BORE_GAS_VOL", "BORE_WAT_VOL"],
        "A2_oil_lags": BASE + [f"oil_lag_{k}" for k in range(1, 11)],
        "P_gas_water_oil_lags": BASE + ["BORE_GAS_VOL", "BORE_WAT_VOL"] + [f"oil_lag_{k}" for k in range(1, 11)],
    }
    tables = {}
    for name, cols in columns.items():
        x_train, y_train = _xy(featured, cols, "train")
        x_val, _ = _xy(featured, cols, "val")
        model = _model()
        model.fit(x_train, y_train)
        table = _explain(model, x_val, cols)
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / "shap_summary.csv", index=False)
        _bar(table, f"{name}: mean |SHAP|", folder / "shap_bar.png")
        tables[name] = table
        print(name, "top", table.iloc[0]["feature"], float(table.iloc[0]["mean_abs_shap"]), flush=True)
    comparison = _comparison(tables, OUT / "shap_comparison.png")
    comparison.to_csv(OUT / "shap_comparison.csv", index=False)
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
