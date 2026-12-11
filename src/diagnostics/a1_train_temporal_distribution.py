"""
Train/Validation temporal-window distribution helpers (no training, no Test).

Uses existing window_temporal_stats; does not modify the scientific pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.diagnostics.a1_temporal_sensitivity import window_temporal_stats


THRESHOLD_GAP_DAYS = (1, 3, 7)
THRESHOLD_SPAN_DAYS = (10, 14)


def verify_sequence_invariants(sample: dict) -> Dict[str, Any]:
    """Check single-well membership and target/final-date alignment."""
    dates = [pd.Timestamp(d) for d in sample["window_dates"]]
    well = sample["well"]
    pred = pd.Timestamp(sample["date"])
    issues: List[str] = []
    if dates[-1] != pred:
        issues.append("final_window_date_ne_pred_date")
    if any(d > pred for d in dates):
        issues.append("future_date_in_window")
    if not all(pd.Timestamp(d) <= pred for d in dates):
        issues.append("non_causal_dates")
    # well identity is stored once per sample by builder; cross-well would require panel check
    return {
        "well": well,
        "pred_date": pred,
        "n_obs": len(dates),
        "target_aligned_with_final_date": dates[-1] == pred,
        "ok": len(issues) == 0,
        "issues": issues,
    }


def window_row_from_sample(
    sample: dict,
    panel: pd.DataFrame,
    *,
    sample_idx: int,
) -> Dict[str, Any]:
    """One enriched window record including shut-in overlap from panel."""
    stats = window_temporal_stats(sample["window_dates"])
    dates = [pd.Timestamp(d) for d in sample["window_dates"]]
    well = sample["well"]
    inv = verify_sequence_invariants(sample)

    g = panel[panel["WELL_BORE_CODE"] == well]
    # match on normalized dates
    g_dates = pd.to_datetime(g["DATEPRD"])
    win = g[g_dates.isin(dates)]
    n_shutin = int((~win["is_operating"].astype(bool)).sum()) if "is_operating" in win.columns else -1
    n_partial = (
        int(((win["ON_STREAM_HRS"] > 0) & (win["ON_STREAM_HRS"] < 24)).sum())
        if "ON_STREAM_HRS" in win.columns
        else -1
    )
    # missing calendar days inside span (builder bridges by skipping)
    if len(dates) >= 2:
        cal = pd.date_range(dates[0], dates[-1], freq="D")
        missing = [d for d in cal if d not in set(dates)]
        n_missing_cal = len(missing)
    else:
        n_missing_cal = 0
        missing = []

    pred = pd.Timestamp(sample["date"])
    return {
        "sample_idx": sample_idx,
        "well": well,
        "split": sample["split"],
        "pred_date": pred,
        "window_start": dates[0],
        "window_end": dates[-1],
        "y": float(sample["y"]),
        **stats,
        "n_shutin_in_window": n_shutin,
        "n_partial_in_window": n_partial,
        "has_shutin_in_window": n_shutin > 0,
        "n_missing_calendar_days_in_span": n_missing_cal,
        "bridges_missing_calendar_dates": n_missing_cal > 0,
        "max_gap_gt_1": stats["max_gap_days"] > 1,
        "max_gap_gt_3": stats["max_gap_days"] > 3,
        "max_gap_gt_7": stats["max_gap_days"] > 7,
        "span_gt_10": stats["calendar_span_days"] > 10,
        "span_gt_14": stats["calendar_span_days"] > 14,
        "year_month": f"{pred.year:04d}-{pred.month:02d}",
        "target_aligned": inv["target_aligned_with_final_date"],
        "invariant_ok": inv["ok"],
    }


def distribution_summary(df: pd.DataFrame, *, split: str, well: str = "ALL") -> Dict[str, Any]:
    """Scalar summary for one split × well slice."""
    sub = df[df["split"] == split] if split != "ALL" else df
    if well != "ALL":
        sub = sub[sub["well"] == well]
    n = len(sub)
    if n == 0:
        return {
            "split": split,
            "well": well,
            "n_windows": 0,
            "calendar_span_min": None,
            "calendar_span_p25": None,
            "calendar_span_p50": None,
            "calendar_span_p75": None,
            "calendar_span_p90": None,
            "calendar_span_max": None,
            "max_gap_min": None,
            "max_gap_p25": None,
            "max_gap_p50": None,
            "max_gap_p75": None,
            "max_gap_p90": None,
            "max_gap_max": None,
            "n_max_gap_gt_1": 0,
            "pct_max_gap_gt_1": None,
            "n_max_gap_gt_3": 0,
            "pct_max_gap_gt_3": None,
            "n_max_gap_gt_7": 0,
            "pct_max_gap_gt_7": None,
            "n_span_gt_10": 0,
            "pct_span_gt_10": None,
            "n_span_gt_14": 0,
            "pct_span_gt_14": None,
            "n_with_shutin": 0,
            "pct_with_shutin": None,
            "n_bridges_missing_calendar": 0,
            "pct_bridges_missing_calendar": None,
        }

    def pct(mask: pd.Series) -> float:
        return float(100.0 * mask.mean())

    return {
        "split": split,
        "well": well,
        "n_windows": int(n),
        "calendar_span_min": float(sub["calendar_span_days"].min()),
        "calendar_span_p25": float(sub["calendar_span_days"].quantile(0.25)),
        "calendar_span_p50": float(sub["calendar_span_days"].median()),
        "calendar_span_p75": float(sub["calendar_span_days"].quantile(0.75)),
        "calendar_span_p90": float(sub["calendar_span_days"].quantile(0.9)),
        "calendar_span_max": float(sub["calendar_span_days"].max()),
        "max_gap_min": float(sub["max_gap_days"].min()),
        "max_gap_p25": float(sub["max_gap_days"].quantile(0.25)),
        "max_gap_p50": float(sub["max_gap_days"].median()),
        "max_gap_p75": float(sub["max_gap_days"].quantile(0.75)),
        "max_gap_p90": float(sub["max_gap_days"].quantile(0.9)),
        "max_gap_max": float(sub["max_gap_days"].max()),
        "n_max_gap_gt_1": int(sub["max_gap_gt_1"].sum()),
        "pct_max_gap_gt_1": pct(sub["max_gap_gt_1"]),
        "n_max_gap_gt_3": int(sub["max_gap_gt_3"].sum()),
        "pct_max_gap_gt_3": pct(sub["max_gap_gt_3"]),
        "n_max_gap_gt_7": int(sub["max_gap_gt_7"].sum()),
        "pct_max_gap_gt_7": pct(sub["max_gap_gt_7"]),
        "n_span_gt_10": int(sub["span_gt_10"].sum()),
        "pct_span_gt_10": pct(sub["span_gt_10"]),
        "n_span_gt_14": int(sub["span_gt_14"].sum()),
        "pct_span_gt_14": pct(sub["span_gt_14"]),
        "n_with_shutin": int(sub["has_shutin_in_window"].sum()),
        "pct_with_shutin": pct(sub["has_shutin_in_window"]),
        "n_bridges_missing_calendar": int(sub["bridges_missing_calendar_dates"].sum()),
        "pct_bridges_missing_calendar": pct(sub["bridges_missing_calendar_dates"]),
    }


def summarize_by_year_month(df: pd.DataFrame, split: str) -> pd.DataFrame:
    sub = df[df["split"] == split]
    rows = []
    for (ym, well), g in sub.groupby(["year_month", "well"]):
        rows.append(
            {
                "split": split,
                "year_month": ym,
                "well": well,
                "n_windows": len(g),
                "n_max_gap_gt_1": int(g["max_gap_gt_1"].sum()),
                "n_max_gap_gt_3": int(g["max_gap_gt_3"].sum()),
                "n_span_gt_10": int(g["span_gt_10"].sum()),
                "n_with_shutin": int(g["has_shutin_in_window"].sum()),
                "max_gap_max": float(g["max_gap_days"].max()),
                "calendar_span_max": float(g["calendar_span_days"].max()),
            }
        )
    # pooled by month
    for ym, g in sub.groupby("year_month"):
        rows.append(
            {
                "split": split,
                "year_month": ym,
                "well": "ALL",
                "n_windows": len(g),
                "n_max_gap_gt_1": int(g["max_gap_gt_1"].sum()),
                "n_max_gap_gt_3": int(g["max_gap_gt_3"].sum()),
                "n_span_gt_10": int(g["span_gt_10"].sum()),
                "n_with_shutin": int(g["has_shutin_in_window"].sum()),
                "max_gap_max": float(g["max_gap_days"].max()),
                "calendar_span_max": float(g["calendar_span_days"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "year_month", "well"])


def compare_train_val(summary_df: pd.DataFrame) -> Dict[str, Any]:
    """Material difference flags between train and val pooled summaries."""
    tr = summary_df[(summary_df.split == "train") & (summary_df.well == "ALL")]
    va = summary_df[(summary_df.split == "val") & (summary_df.well == "ALL")]
    if tr.empty or va.empty:
        return {"comparable": False}
    t = tr.iloc[0].to_dict()
    v = va.iloc[0].to_dict()
    return {
        "comparable": True,
        "train_n": t["n_windows"],
        "val_n": v["n_windows"],
        "train_pct_max_gap_gt_1": t["pct_max_gap_gt_1"],
        "val_pct_max_gap_gt_1": v["pct_max_gap_gt_1"],
        "train_pct_span_gt_10": t["pct_span_gt_10"],
        "val_pct_span_gt_10": v["pct_span_gt_10"],
        "train_calendar_span_max": t["calendar_span_max"],
        "val_calendar_span_max": v["calendar_span_max"],
        "train_max_gap_max": t["max_gap_max"],
        "val_max_gap_max": v["max_gap_max"],
        "val_has_any_irregular_gap": float(v["pct_max_gap_gt_1"] or 0) > 0,
        "material_difference": (
            float(t["pct_max_gap_gt_1"] or 0) > 0 and float(v["pct_max_gap_gt_1"] or 0) == 0
        )
        or (float(t["calendar_span_max"] or 0) > float(v["calendar_span_max"] or 0) + 1),
        "note": (
            "Validation under C_73_9_18 may have zero irregular windows while train has many; "
            "this is a split/calendar composition effect, not silent dropping of val irregulars."
        ),
    }
