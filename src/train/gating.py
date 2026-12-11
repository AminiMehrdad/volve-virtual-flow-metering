"""
Causal gating features and selection for Task B residual models.

All features are available at prediction time (no same-day target / future info).
Thresholds are chosen on train quantiles; selection score uses validation only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def calendar_days_since_prev_operating(
    df: pd.DataFrame,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.Series:
    """
    Calendar days since the previous operating day within well (causal).
    On the first operating day of a well: NaN.
    On consecutive operating days: 1.
    On a restart after a shut-in of L calendar days: L (gap between dates).
    On shut-in days: days since last operating day (increasing).
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.sort_values([well_col, date_col]).groupby(well_col, sort=False):
        dates = pd.to_datetime(g[date_col]).to_numpy()
        operating = g["is_operating"].to_numpy()
        vals = np.full(len(g), np.nan, dtype=float)
        last_op_date = None
        for i in range(len(g)):
            if last_op_date is not None:
                vals[i] = (pd.Timestamp(dates[i]) - pd.Timestamp(last_op_date)).days
            if operating[i]:
                last_op_date = dates[i]
        out.loc[g.index] = vals
    return out


def is_restart_day(df: pd.DataFrame, well_col: str = "WELL_BORE_CODE") -> pd.Series:
    """True when today is operating and the previous calendar row in-well was shut-in."""
    out = pd.Series(False, index=df.index)
    for _, g in df.sort_values([well_col, "DATEPRD"]).groupby(well_col, sort=False):
        prev_shut = g["is_shutin"].shift(1)
        out.loc[g.index] = (g["is_operating"] & (prev_shut == True)).to_numpy()  # noqa: E712
    return out.astype(bool)


def add_gate_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Experiment-only causal features (does not alter baseline processed schema permanently).
    Safe to call on a copy.
    """
    out = df.copy()
    out["gate_calendar_days_since_prev_operating"] = calendar_days_since_prev_operating(out)
    out["gate_is_restart"] = is_restart_day(out).astype(int)

    # Recent production variability / decline from operating lags (known at prediction time)
    lag_cols = [f"rate_per_hour_lag{i}_operating" for i in range(1, 8)]
    present = [c for c in lag_cols if c in out.columns]
    if len(present) >= 2:
        mat = out[present].astype(float).to_numpy()
        # mean absolute successive difference across available lags
        diffs = np.abs(np.diff(mat, axis=1))
        with np.errstate(all="ignore"):
            out["gate_recent_abs_change_mean"] = np.nanmean(diffs, axis=1)
            out["gate_recent_rate_std"] = np.nanstd(mat, axis=1)
    else:
        out["gate_recent_abs_change_mean"] = np.nan
        out["gate_recent_rate_std"] = np.nan

    if "rate_per_hour_lag1_operating" in out.columns and "rate_per_hour_lag3_operating" in out.columns:
        out["gate_recent_decline"] = (
            out["rate_per_hour_lag1_operating"].astype(float)
            - out["rate_per_hour_lag3_operating"].astype(float)
        )
    else:
        out["gate_recent_decline"] = np.nan

    # Operational sensor "change" proxies: only lag1 sensors exist in baseline schema.
    # Use lag1 level as weak proxy AND note unavailability of true Δ without lag2 sensors.
    for src, name in [
        ("AVG_CHOKE_SIZE_P_lag1", "gate_choke_lag1"),
        ("AVG_WHP_P_lag1", "gate_whp_lag1"),
        ("DP_CHOKE_SIZE_lag1", "gate_dp_choke_lag1"),
    ]:
        out[name] = out[src].astype(float) if src in out.columns else np.nan

    return out


GATE_CANDIDATE_COLS = [
    "gate_calendar_days_since_prev_operating",
    "gate_is_restart",
    "gate_recent_abs_change_mean",
    "gate_recent_rate_std",
    "gate_recent_decline",
    "gate_choke_lag1",
    "gate_whp_lag1",
    "gate_dp_choke_lag1",
]


@dataclass
class GateSpec:
    feature: str
    threshold: float
    direction: str  # "ge" => gate ON when feature >= thr; "le" => feature <= thr
    train_quantile: float

    def apply(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature].astype(float).to_numpy()
        if self.direction == "ge":
            return np.isfinite(x) & (x >= self.threshold)
        if self.direction == "le":
            return np.isfinite(x) & (x <= self.threshold)
        if self.direction == "eq1":
            return np.isfinite(x) & (x == 1)
        raise ValueError(self.direction)


def train_quantile_thresholds(
    train_df: pd.DataFrame, feature: str, quantiles: Sequence[float]
) -> List[float]:
    s = train_df[feature].astype(float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return []
    return [float(np.quantile(s, q)) for q in quantiles]


def select_gate_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    residual_pred_val: np.ndarray,
    persist_val: np.ndarray,
    y_val: np.ndarray,
    candidate_features: Sequence[str],
    quantiles: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> Tuple[Optional[GateSpec], pd.DataFrame]:
    """
    Choose gate feature/threshold using TRAIN quantiles and VALIDATION skill.
    Gate ON -> residual prediction; Gate OFF -> persistence.
    Binary restart feature uses direction eq1 (no quantile).
    """
    from src.utils.metrics import regression_metrics

    rows = []
    best: Optional[Tuple[float, GateSpec]] = None  # maximize skill

    for feat in candidate_features:
        if feat not in train_df.columns or feat not in val_df.columns:
            continue
        specs: List[GateSpec] = []
        if feat == "gate_is_restart":
            specs.append(GateSpec(feat, 1.0, "eq1", float("nan")))
        else:
            for q, thr in zip(quantiles, train_quantile_thresholds(train_df, feat, quantiles)):
                # high variability / long gap / decline magnitude: try both directions
                specs.append(GateSpec(feat, thr, "ge", q))
                specs.append(GateSpec(feat, thr, "le", q))

        for spec in specs:
            on = spec.apply(val_df)
            if on.sum() < 5 or (~on).sum() < 5:
                continue
            blended = np.where(on, residual_pred_val, persist_val)
            m = regression_metrics(y_val, blended, persist_val)
            skill = m["skill_vs_persistence"]
            rows.append(
                {
                    "feature": spec.feature,
                    "threshold": spec.threshold,
                    "direction": spec.direction,
                    "train_quantile": spec.train_quantile,
                    "n_gate_on": int(on.sum()),
                    "n_gate_off": int((~on).sum()),
                    "skill": skill,
                    "R2": m["R2"],
                    "MAE": m["MAE"],
                    "MSE": m["MSE"],
                    "RMSE": m["RMSE"],
                    "MASE": m["MASE"],
                }
            )
            if np.isfinite(skill) and (best is None or skill > best[0]):
                best = (float(skill), spec)

    table = pd.DataFrame(rows).sort_values("skill", ascending=False) if rows else pd.DataFrame()
    return (best[1] if best else None), table


def blend_gated(
    residual_pred: np.ndarray, persist: np.ndarray, gate_on: np.ndarray
) -> np.ndarray:
    return np.where(gate_on, residual_pred, persist)
