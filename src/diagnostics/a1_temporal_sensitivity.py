"""
Validation-only temporal / ON_STREAM_HRS sensitivity helpers for Task A1.

Does not modify the scientific pipeline. Thresholds for span/gap groups must be
defined before inspecting group metrics (see configs/diagnostics/).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils.metrics import regression_metrics


def window_temporal_stats(window_dates: Sequence[pd.Timestamp]) -> Dict[str, float]:
    """
    Compute calendar span and inter-observation gap statistics for one window.

    calendar_span_days = (last - first).days  (9 for 10 contiguous calendar days)
    max_gap_days = max adjacent observed-row delta in days
    n_gaps_gt_1 = count of adjacent steps with delta > 1
    """
    dates = [pd.Timestamp(d) for d in window_dates]
    if len(dates) < 2:
        return {
            "calendar_span_days": 0.0,
            "max_gap_days": 0.0,
            "n_gaps_gt_1": 0.0,
            "n_obs": float(len(dates)),
            "mean_gap_days": float("nan"),
        }
    deltas = [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))]
    return {
        "calendar_span_days": float((dates[-1] - dates[0]).days),
        "max_gap_days": float(max(deltas)),
        "n_gaps_gt_1": float(sum(1 for d in deltas if d > 1)),
        "n_obs": float(len(dates)),
        "mean_gap_days": float(np.mean(deltas)),
    }


def assign_gap_group(max_gap_days: float, rules: Dict[str, Any]) -> str:
    """
    Predeclared mutually exclusive gap groups:
      contiguous: max_gap_days <= 1
      mild_gaps: 1 < max_gap_days <= mild_max_gap_days
      large_gaps: max_gap_days > mild_max_gap_days
    """
    mild_max = float(rules.get("mild_max_gap_days", 3))
    if max_gap_days <= 1:
        return "contiguous"
    if max_gap_days <= mild_max:
        return "mild_gaps"
    return "large_gaps"


def assign_span_group(calendar_span_days: float, rules: Dict[str, Any]) -> str:
    """
    Predeclared span groups:
      short_span: span <= short_max_span_days
      medium_span: short_max < span <= medium_max_span_days
      long_span: span > medium_max_span_days
    """
    short_max = float(rules.get("short_max_span_days", 9))
    medium_max = float(rules.get("medium_max_span_days", 14))
    if calendar_span_days <= short_max:
        return "short_span"
    if calendar_span_days <= medium_max:
        return "medium_span"
    return "long_span"


def enrich_samples_with_temporal_stats(
    samples: List[dict],
    gap_rules: Dict[str, Any],
    span_rules: Dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(samples):
        stats = window_temporal_stats(s["window_dates"])
        rows.append(
            {
                "sample_idx": i,
                "well": s["well"],
                "pred_date": pd.Timestamp(s["date"]),
                "split": s["split"],
                "y": float(s["y"]),
                **stats,
                "gap_group": assign_gap_group(stats["max_gap_days"], gap_rules),
                "span_group": assign_span_group(stats["calendar_span_days"], span_rules),
            }
        )
    return pd.DataFrame(rows)


def metrics_records(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wells: np.ndarray,
    *,
    model_name: str,
    split_scope: str,
    group_type: Optional[str] = None,
    group_labels: Optional[np.ndarray] = None,
    min_n: int = 30,
) -> List[Dict[str, Any]]:
    """Pooled + per-well metrics; optionally stratified by group_labels."""
    out: List[Dict[str, Any]] = []

    def _add(well: str, yt: np.ndarray, yp: np.ndarray, group: Optional[str]) -> None:
        m = regression_metrics(yt, yp)
        n = int(m["n"])
        insuff = n < min_n
        out.append(
            {
                "model": model_name,
                "split_scope": split_scope,
                "well": well,
                "group_type": group_type,
                "group": group,
                "n": n,
                "MAE": float("nan") if insuff else m["MAE"],
                "RMSE": float("nan") if insuff else m["RMSE"],
                "R2": float("nan") if insuff else m["R2"],
                "WAPE": float("nan") if insuff else m["WAPE"],
                "insufficient_n": insuff,
                "min_n_threshold": min_n,
                "metrics_status": "insufficient_n" if insuff else "ok",
                "evidence_class": "descriptive_diagnostic",
            }
        )

    if group_labels is None:
        _add("ALL", y_true, y_pred, None)
        for w in sorted(set(np.asarray(wells).tolist())):
            mask = np.asarray(wells) == w
            _add(w, y_true[mask], y_pred[mask], None)
        return out

    labels = np.asarray(group_labels)
    for g in sorted(set(labels.tolist())):
        mask = labels == g
        _add("ALL", y_true[mask], y_pred[mask], str(g))
        wells_g = np.asarray(wells)[mask]
        for w in sorted(set(wells_g.tolist())):
            m2 = mask & (np.asarray(wells) == w)
            _add(w, y_true[m2], y_pred[m2], str(g))
    return out


def drop_feature_channel(
    X: np.ndarray, feature_cols: Sequence[str], drop: str
) -> Tuple[np.ndarray, List[str]]:
    idx = list(feature_cols).index(drop)
    keep = [i for i in range(len(feature_cols)) if i != idx]
    cols = [c for c in feature_cols if c != drop]
    return X[:, :, keep].copy(), cols


def hours_only_last_day(
    X: np.ndarray, feature_cols: Sequence[str], hours_col: str = "ON_STREAM_HRS"
) -> np.ndarray:
    """Prediction-day (final timestep) ON_STREAM_HRS as shape (N, 1)."""
    idx = list(feature_cols).index(hours_col)
    return X[:, -1, idx : idx + 1].astype(float)
