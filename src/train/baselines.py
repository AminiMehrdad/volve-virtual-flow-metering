"""Baselines for Task A (A0/A1/A2) and Task B. No PSO / no neural nets."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.utils.metrics import assert_r2_identity, block_bootstrap_ci, regression_metrics

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover — missing libomp / binary issues
    XGBRegressor = None


FEATURE_SETS = {
    "A0_with_fluids": [
        "ON_STREAM_HRS",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_DOWNHOLE_TEMPERATURE",
        "AVG_DP_TUBING",
        "AVG_CHOKE_SIZE_P",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "DP_CHOKE_SIZE",
        "BORE_GAS_VOL",
        "BORE_WAT_VOL",
    ],
    "A1_sensors_only": [
        "ON_STREAM_HRS",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_DOWNHOLE_TEMPERATURE",
        "AVG_DP_TUBING",
        "AVG_CHOKE_SIZE_P",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "DP_CHOKE_SIZE",
    ],
    "A2_sensors_plus_oil_lags": [
        "ON_STREAM_HRS",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_DOWNHOLE_TEMPERATURE",
        "AVG_DP_TUBING",
        "AVG_CHOKE_SIZE_P",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "DP_CHOKE_SIZE",
        "BORE_OIL_VOL_lag1",
        "BORE_OIL_VOL_lag2",
        "BORE_OIL_VOL_lag3",
        "BORE_OIL_VOL_lag4",
        "BORE_OIL_VOL_lag5",
        "BORE_OIL_VOL_lag6",
        "BORE_OIL_VOL_lag7",
        "BORE_OIL_VOL_lag8",
        "BORE_OIL_VOL_lag9",
        "BORE_OIL_VOL_lag10",
    ],
}


def eval_slice(y_true, y_pred, y_persist=None, bootstrap_cfg: Optional[dict] = None, check_r2: bool = True) -> Dict:
    m = regression_metrics(y_true, y_pred, y_persist)
    if check_r2:
        assert_r2_identity(m)
    out = dict(m)
    if bootstrap_cfg:
        ci = block_bootstrap_ci(
            y_true,
            y_pred,
            metric="R2",
            n_resamples=int(bootstrap_cfg.get("n_resamples", 500)),
            block_length=int(bootstrap_cfg.get("block_length", 7)),
            seed=int(bootstrap_cfg.get("seed", 42)),
            ci_level=float(bootstrap_cfg.get("ci_level", 0.95)),
            y_persist=y_persist,
        )
        out["R2_ci_low"] = ci["ci_low"]
        out["R2_ci_high"] = ci["ci_high"]
    return out


def _fit_predict_linear(train, eval_df, feature_cols, target_col, model):
    cols = [c for c in feature_cols if c in train.columns]
    tr = train.dropna(subset=cols + [target_col]).copy()
    pred = np.full(len(eval_df), np.nan, dtype=float)
    if len(tr) == 0:
        return pred, None, None
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(tr[cols].astype(float).to_numpy())
    y_tr = tr[target_col].astype(float).to_numpy()
    model.fit(x_tr, y_tr)
    feats = eval_df[cols].astype(float).to_numpy()
    ok = np.isfinite(feats).all(axis=1)
    if ok.any():
        pred[ok] = model.predict(scaler.transform(feats[ok]))
    return pred, model, scaler


def linear_regression(train, eval_df, feature_cols, target_col="BORE_OIL_VOL"):
    return _fit_predict_linear(train, eval_df, feature_cols, target_col, LinearRegression())[0]


def ridge_regression(train, eval_df, feature_cols, target_col="BORE_OIL_VOL", alpha=1.0):
    return _fit_predict_linear(train, eval_df, feature_cols, target_col, Ridge(alpha=alpha))[0]


def elastic_net(train, eval_df, feature_cols, target_col="BORE_OIL_VOL", alpha=0.1, l1_ratio=0.5):
    return _fit_predict_linear(
        train, eval_df, feature_cols, target_col, ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)
    )[0]


def xgboost_fixed(
    train,
    eval_df,
    feature_cols,
    target_col="BORE_OIL_VOL",
    params: Optional[dict] = None,
):
    if XGBRegressor is None:
        raise ImportError("xgboost unavailable (install libomp / xgboost)")
    cols = [c for c in feature_cols if c in train.columns]
    tr = train.dropna(subset=cols + [target_col]).copy()
    pred = np.full(len(eval_df), np.nan, dtype=float)
    if len(tr) == 0:
        return pred
    p = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 2,
    }
    if params:
        p.update(params)
    model = XGBRegressor(**p)
    model.fit(tr[cols].astype(float), tr[target_col].astype(float))
    feats = eval_df[cols].astype(float)
    ok = feats.notna().all(axis=1).to_numpy()
    if ok.any():
        pred[ok] = model.predict(feats.loc[ok])
    return pred


def _predict_grid_member(name, params, train, val, feature_cols, target_col):
    if name == "ridge":
        return ridge_regression(train, val, feature_cols, target_col, **params)
    if name == "elastic_net":
        return elastic_net(train, val, feature_cols, target_col, **params)
    if name == "xgboost":
        if XGBRegressor is None:
            return None
        return xgboost_fixed(train, val, feature_cols, target_col, params=params)
    if name == "linear":
        return linear_regression(train, val, feature_cols, target_col)
    raise ValueError(name)


def select_on_validation(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    grid: List[Tuple[str, dict]],
    y_persist_val: Optional[np.ndarray] = None,
) -> Tuple[str, dict, float]:
    """Pick best (model_name, params) on VALIDATION MSE only (no test peeking)."""
    best = None
    for name, params in grid:
        pred = _predict_grid_member(name, params, train, val, feature_cols, target_col)
        if pred is None:
            continue
        m = regression_metrics(val[target_col].to_numpy(), pred, y_persist_val)
        score = m["MSE"]
        if best is None or score < best[2]:
            best = (name, params, score)
    assert best is not None
    return best


def select_best_per_family(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    grid: List[Tuple[str, dict]],
    y_persist_val: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[str, dict, float]]:
    """Best params within each classical family on VALIDATION MSE."""
    best_by: Dict[str, Tuple[str, dict, float]] = {}
    for name, params in grid:
        pred = _predict_grid_member(name, params, train, val, feature_cols, target_col)
        if pred is None:
            continue
        m = regression_metrics(val[target_col].to_numpy(), pred, y_persist_val)
        score = m["MSE"]
        if name not in best_by or score < best_by[name][2]:
            best_by[name] = (name, params, score)
    return best_by


def oil_gas_only(train, eval_df, target_col="BORE_OIL_VOL"):
    return linear_regression(train, eval_df, ["BORE_GAS_VOL"], target_col)


def oil_gas_ratio_causal(train, eval_df, well_col="WELL_BORE_CODE") -> np.ndarray:
    """
    oil_hat = same-day gas * causal last-operating oil/gas ratio.
    Named oil_gas_ratio (≈0.0066), NOT GOR (GOR = gas/oil ≈ 1/0.0066).
    """
    hist = pd.concat([train, eval_df], axis=0, ignore_index=True).sort_values([well_col, "DATEPRD"])
    last_ratio: Dict[str, float] = {}
    records = []
    for _, r in hist.iterrows():
        w = str(r[well_col])
        records.append({well_col: w, "DATEPRD": r["DATEPRD"], "_oil_gas_ratio": last_ratio.get(w, np.nan)})
        if bool(r["is_operating"]) and float(r["BORE_GAS_VOL"]) > 0 and float(r["BORE_OIL_VOL"]) > 0:
            last_ratio[w] = float(r["BORE_OIL_VOL"]) / float(r["BORE_GAS_VOL"])
    ratio_df = pd.DataFrame(records).drop_duplicates([well_col, "DATEPRD"], keep="last")
    key = eval_df[[well_col, "DATEPRD"]].merge(ratio_df, on=[well_col, "DATEPRD"], how="left")
    if len(key) != len(eval_df):
        raise RuntimeError("oil_gas_ratio merge changed row count")
    return eval_df["BORE_GAS_VOL"].to_numpy(dtype=float) * key["_oil_gas_ratio"].to_numpy(dtype=float)


# Task B helpers
def persistence_last_operating(eval_df):
    return eval_df["last_operating_rate"].to_numpy(dtype=float)


def raw_yesterday_rate(eval_df):
    return eval_df["rate_per_hour_lag1"].to_numpy(dtype=float)


def ma7_operating(eval_df):
    cols = [f"rate_per_hour_lag{i}_operating" for i in range(1, 8)]
    return np.nanmean(eval_df[cols].astype(float).to_numpy(), axis=1)


def oil_gas_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for w, g in df.groupby("WELL_BORE_CODE"):
        op = g[g["is_operating"] & (g["BORE_OIL_VOL"] > 0) & (g["BORE_GAS_VOL"] > 0)]
        corr = float(op["BORE_OIL_VOL"].corr(op["BORE_GAS_VOL"])) if len(op) > 2 else float("nan")
        ratio = op["BORE_OIL_VOL"] / op["BORE_GAS_VOL"]
        rows.append(
            {
                "WELL_BORE_CODE": w,
                "n_operating_pos": int(len(op)),
                "oil_gas_corr": corr,
                "oil_gas_ratio_mean": float(ratio.mean()) if len(ratio) else float("nan"),
                "oil_gas_ratio_std": float(ratio.std()) if len(ratio) > 1 else float("nan"),
                "oil_gas_ratio_cv": float(ratio.std() / ratio.mean()) if len(ratio) > 1 and ratio.mean() else float("nan"),
                "implied_GOR_mean_gas_per_oil": float(1.0 / ratio.mean()) if len(ratio) and ratio.mean() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# Back-compat aliases used by older scripts
task_a_linear = lambda train, ev, feats, target="BORE_OIL_VOL": (linear_regression(train, ev, feats, target), None, None)
task_a_linear_gas_only = oil_gas_only
task_a_gor_causal = oil_gas_ratio_causal
task_b_persistence_last_operating = persistence_last_operating
task_b_raw_yesterday_rate = raw_yesterday_rate
task_b_ma7_operating = ma7_operating
task_b_linear = lambda train, ev, feats, target="rate_per_hour": linear_regression(train, ev, feats, target)
