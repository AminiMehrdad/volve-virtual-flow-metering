"""
Helpers for A1 irregular-vs-contiguous training-window sensitivity.

Diagnostic only. Does not modify the production A1 pipeline or model modules.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.data.a1_sequences import A1SequencePreprocessor
from src.diagnostics.a1_temporal_sensitivity import window_temporal_stats
from src.utils.metrics import regression_metrics


def adjacent_day_deltas(window_dates: Sequence[pd.Timestamp]) -> List[int]:
    dates = [pd.Timestamp(d).normalize() for d in window_dates]
    if len(dates) < 2:
        return []
    return [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))]


def is_contiguous_calendar_window(window_dates: Sequence[pd.Timestamp]) -> bool:
    """
    True iff every adjacent pair of observations is exactly one calendar day apart.

    Equivalent to all adjacent deltas == 1 (and therefore calendar_span == n_obs - 1
    for unique chronological dates).
    """
    deltas = adjacent_day_deltas(window_dates)
    if not deltas:
        return True
    return all(d == 1 for d in deltas)


def filter_contiguous_samples(samples: Sequence[dict]) -> List[dict]:
    """Keep only samples whose window_dates are fully calendar-contiguous."""
    return [s for s in samples if is_contiguous_calendar_window(s["window_dates"])]


def sample_key(sample: dict) -> Tuple[str, pd.Timestamp]:
    return (str(sample["well"]), pd.Timestamp(sample["date"]).normalize())


def keys_from_samples(samples: Sequence[dict]) -> Set[Tuple[str, pd.Timestamp]]:
    return {sample_key(s) for s in samples}


def select_samples_by_keys(
    samples: Sequence[dict],
    keys: Iterable[Tuple[str, pd.Timestamp]],
) -> List[dict]:
    want = {(str(w), pd.Timestamp(d).normalize()) for w, d in keys}
    selected = [s for s in samples if sample_key(s) in want]
    selected.sort(key=lambda s: (str(s["well"]), pd.Timestamp(s["date"])))
    return selected


def window_date_keys(samples: Sequence[dict]) -> Set[Tuple[str, pd.Timestamp]]:
    """Union of (well, date) appearing in any training window history."""
    out: Set[Tuple[str, pd.Timestamp]] = set()
    for s in samples:
        well = str(s["well"])
        for d in s["window_dates"]:
            out.add((well, pd.Timestamp(d).normalize()))
    return out


def fit_preprocessor_on_arm_window_rows(
    df_tv: pd.DataFrame,
    feature_cols: Sequence[str],
    train_samples_arm: Sequence[dict],
) -> A1SequencePreprocessor:
    """
    Fit impute medians + StandardScaler on train-split daily rows that appear
    in this arm's training windows only (operating preferred when available).
    """
    keys = window_date_keys(train_samples_arm)
    if not keys:
        raise RuntimeError("Arm has no training windows for preprocessor fit")

    work = df_tv.copy()
    work["_arm_key"] = list(
        zip(
            work["WELL_BORE_CODE"].astype(str),
            pd.to_datetime(work["DATEPRD"]).dt.normalize(),
        )
    )
    sub = work[work["_arm_key"].isin(keys)].copy()
    sub = sub[sub["split"].astype(str) == "train"].copy()
    if sub.empty:
        raise RuntimeError("No train-split rows found for arm preprocessor fit")
    if "is_operating" in sub.columns:
        op = sub[sub["is_operating"] == True]  # noqa: E712
        if len(op):
            sub = op
    sub = sub.drop(columns=["_arm_key"])
    prep = A1SequencePreprocessor(feature_cols=list(feature_cols))
    return prep.fit(sub)


def compare_preprocessor_states(
    state_a: Dict[str, Any],
    state_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Describe concrete preprocessing differences between two fitted arms."""
    med_a = state_a.get("train_medians") or {}
    med_b = state_b.get("train_medians") or {}
    mean_a = state_a.get("scaler_mean")
    mean_b = state_b.get("scaler_mean")
    scale_a = state_a.get("scaler_scale")
    scale_b = state_b.get("scaler_scale")

    median_deltas = {}
    for c in sorted(set(med_a) | set(med_b)):
        va = med_a.get(c)
        vb = med_b.get(c)
        if va is None or vb is None:
            median_deltas[c] = None
        else:
            median_deltas[c] = float(vb) - float(va)

    mean_max_abs = None
    scale_max_abs = None
    if mean_a is not None and mean_b is not None:
        mean_max_abs = float(np.max(np.abs(np.asarray(mean_b) - np.asarray(mean_a))))
    if scale_a is not None and scale_b is not None:
        scale_max_abs = float(np.max(np.abs(np.asarray(scale_b) - np.asarray(scale_a))))

    identical = (
        med_a == med_b
        and mean_a == mean_b
        and scale_a == scale_b
        and state_a.get("feature_cols") == state_b.get("feature_cols")
    )
    return {
        "identical": identical,
        "feature_cols_match": state_a.get("feature_cols") == state_b.get("feature_cols"),
        "median_deltas_b_minus_a": median_deltas,
        "scaler_mean_max_abs_diff": mean_max_abs,
        "scaler_scale_max_abs_diff": scale_max_abs,
    }


def training_window_counts(
    train_all: Sequence[dict],
    train_contiguous: Sequence[dict],
) -> Dict[str, Any]:
    """Overall and per-well window counts for both arms."""
    wells = sorted({str(s["well"]) for s in train_all})
    per_well = []
    for w in wells:
        n_all = sum(1 for s in train_all if str(s["well"]) == w)
        n_c = sum(1 for s in train_contiguous if str(s["well"]) == w)
        per_well.append(
            {
                "well": w,
                "n_train_original": n_all,
                "n_train_contiguous": n_c,
                "n_train_irregular_excluded": n_all - n_c,
                "pct_contiguous": (100.0 * n_c / n_all) if n_all else None,
            }
        )
    n_all = len(train_all)
    n_c = len(train_contiguous)
    return {
        "n_train_original": n_all,
        "n_train_contiguous": n_c,
        "n_train_irregular_excluded": n_all - n_c,
        "pct_contiguous": (100.0 * n_c / n_all) if n_all else None,
        "per_well": per_well,
    }


def pooled_and_per_well_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wells: np.ndarray,
    *,
    arm: str,
    min_n: int = 1,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def _row(well: str, yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
        m = regression_metrics(yt, yp)
        n = int(m["n"])
        insuff = n < min_n
        return {
            "arm": arm,
            "well": well,
            "n": n,
            "MAE": float("nan") if insuff else m["MAE"],
            "RMSE": float("nan") if insuff else m["RMSE"],
            "R2": float("nan") if insuff else m["R2"],
            "WAPE": float("nan") if insuff else m["WAPE"],
            "insufficient_n": insuff,
            "evidence_class": "descriptive_diagnostic_not_model_selection",
        }

    out.append(_row("ALL", y_true, y_pred))
    for w in sorted(set(np.asarray(wells).tolist())):
        mask = np.asarray(wells) == w
        out.append(_row(w, y_true[mask], y_pred[mask]))
    return out


def summarize_window_temporal(samples: Sequence[dict]) -> Dict[str, Any]:
    if not samples:
        return {"n": 0}
    rows = [window_temporal_stats(s["window_dates"]) for s in samples]
    df = pd.DataFrame(rows)
    return {
        "n": int(len(df)),
        "max_gap_max": float(df["max_gap_days"].max()),
        "calendar_span_max": float(df["calendar_span_days"].max()),
        "n_max_gap_gt_1": int((df["max_gap_days"] > 1).sum()),
        "pct_max_gap_gt_1": float(100.0 * (df["max_gap_days"] > 1).mean()),
    }
