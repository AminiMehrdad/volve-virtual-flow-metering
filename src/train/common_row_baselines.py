"""Classical baselines scored on the exact primary-arm sample rows.

Hyperparameters are fixed. This is not a search and it does not read Test.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data.model_images import ModelTensors
from src.utils.metrics import regression_metrics

LAGS = [f"BORE_OIL_VOL_lag{i}" for i in range(1, 11)]


def _lookup_lags(panel: pd.DataFrame, wells: np.ndarray, dates: np.ndarray) -> np.ndarray:
    key = panel[["WELL_BORE_CODE", "DATEPRD", *LAGS]].copy()
    key["DATEPRD"] = pd.to_datetime(key["DATEPRD"])
    want = pd.DataFrame({"WELL_BORE_CODE": wells, "DATEPRD": pd.to_datetime(dates)})
    merged = want.merge(key, on=["WELL_BORE_CODE", "DATEPRD"], how="left")
    if len(merged) != len(want):
        raise RuntimeError("Lag lookup changed the sample count")
    return merged[LAGS].astype(float).to_numpy()


def _fit_predict(model, x_train, y_train, x_eval) -> np.ndarray:
    model.fit(x_train, y_train)
    return np.asarray(model.predict(x_eval), dtype=float).ravel()


def _xgb(seed: int) -> XGBRegressor:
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


def _scaled_lags(train: ModelTensors, val: ModelTensors, panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw_tr = np.array(_lookup_lags(panel, train.wells, train.dates), dtype=float, copy=True)
    raw_va = np.array(_lookup_lags(panel, val.wells, val.dates), dtype=float, copy=True)
    med = np.nanmedian(raw_tr, axis=0)
    for block in (raw_tr, raw_va):
        inds = np.where(~np.isfinite(block))
        block[inds] = np.take(med, inds[1])
    scaler = StandardScaler().fit(raw_tr)
    return scaler.transform(raw_tr), scaler.transform(raw_va)


def prediction_bundle(
    train: ModelTensors,
    val: ModelTensors,
    panel: pd.DataFrame,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Predictions on the validation samples, in the same order as `val`."""
    x_tr, y_tr = train.tabular, train.y_oil
    x_va = val.tabular
    lag_tr, lag_va = _scaled_lags(train, val, panel)
    a2_tr = np.column_stack([x_tr, lag_tr])
    a2_va = np.column_stack([x_va, lag_va])
    return {
        "persistence": val.y_persist.copy(),
        "A1_linear": _fit_predict(LinearRegression(), x_tr, y_tr, x_va),
        "A1_ridge": _fit_predict(Ridge(alpha=1.0), x_tr, y_tr, x_va),
        "A1_xgboost": _fit_predict(_xgb(seed), x_tr, y_tr, x_va),
        "A2_linear": _fit_predict(LinearRegression(), a2_tr, y_tr, a2_va),
        "A2_ridge": _fit_predict(Ridge(alpha=1.0), a2_tr, y_tr, a2_va),
        "A2_xgboost": _fit_predict(_xgb(seed), a2_tr, y_tr, a2_va),
    }


def _slice_metrics(y, pred, persist, wells, name: str) -> List[dict]:
    rows = []

    def one(label, mask):
        m = regression_metrics(y[mask], pred[mask], persist[mask])
        m["model"] = name
        m["slice"] = label
        rows.append(m)

    one("pooled", np.ones(len(y), dtype=bool))
    per_well = []
    for well in sorted(set(map(str, wells))):
        mask = np.asarray(wells).astype(str) == well
        one(well, mask)
        per_well.append(rows[-1])
    macro = {"model": name, "slice": "macro"}
    for key in ("R2", "MAE", "RMSE", "MASE", "skill_vs_persistence", "var_y"):
        macro[key] = float(np.nanmean([r[key] for r in per_well]))
    macro["n"] = int(np.sum([r["n"] for r in per_well]))
    rows.append(macro)
    return rows


def metrics_table(
    val: ModelTensors,
    predictions: Dict[str, np.ndarray],
    skill_reference: str | None = None,
) -> pd.DataFrame:
    rows: List[dict] = []
    for name, pred in predictions.items():
        rows.extend(_slice_metrics(val.y_oil, pred, val.y_persist, val.wells, name))
    table = pd.DataFrame(rows)
    pooled = table[table["slice"] == "pooled"]
    any_names = ["persistence", "A1_linear", "A1_ridge", "A1_xgboost", "A2_linear", "A2_ridge", "A2_xgboost"]
    equal_names = ["persistence", "A1_linear", "A1_ridge", "A1_xgboost"]
    if skill_reference is None:
        skill_reference = str(pooled[pooled["model"].isin(any_names)].sort_values("MSE").iloc[0]["model"])
    equal_reference = str(pooled[pooled["model"].isin(equal_names)].sort_values("MSE").iloc[0]["model"])
    # The reference model is chosen on the pooled validation slice only.
    # Skill on every other slice uses that same model's error on that slice.
    table["skill_vs_best_classical"] = np.nan
    table["skill_vs_best_equal_info"] = np.nan
    table["best_classical_baseline"] = skill_reference
    table["best_equal_info_baseline"] = equal_reference
    slices = [s for s in table["slice"].unique() if s != "macro"]
    for sl in slices:
        ref_mse = float(table[(table["model"] == skill_reference) & (table["slice"] == sl)]["MSE"].iloc[0])
        eq_mse = float(table[(table["model"] == equal_reference) & (table["slice"] == sl)]["MSE"].iloc[0])
        mask = table["slice"] == sl
        table.loc[mask, "skill_vs_best_classical"] = _skill(table.loc[mask, "MSE"].to_numpy(), ref_mse)
        table.loc[mask, "skill_vs_best_equal_info"] = _skill(table.loc[mask, "MSE"].to_numpy(), eq_mse)
    for model in table["model"].unique():
        wells = table[(table["model"] == model) & ~table["slice"].isin(["pooled", "macro"])]
        macro_mask = (table["model"] == model) & (table["slice"] == "macro")
        table.loc[macro_mask, "skill_vs_best_classical"] = float(np.nanmean(wells["skill_vs_best_classical"]))
        table.loc[macro_mask, "skill_vs_best_equal_info"] = float(np.nanmean(wells["skill_vs_best_equal_info"]))
        table.loc[macro_mask, "MSE"] = float(np.nanmean(wells["MSE"]))
    return table


def _skill(mse, reference_mse: float) -> np.ndarray:
    out = np.full(np.shape(mse), np.nan, dtype=float)
    if not np.isfinite(reference_mse) or reference_mse == 0.0:
        return out
    return 1.0 - np.asarray(mse, dtype=float) / float(reference_mse)
