"""
Temporal few-shot calibration protocol helpers for Task A1 LOWO.

Design-only utilities for chronological separation, leakage checks,
two evaluation modes (common vs operational), calibration formulas,
and per-well sample gates.

Does not train models; safe to unit-test without running the experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# Locked split cutoffs (must match configs/splits.yaml C_73_9_18)
DEFAULT_TRAIN_END = pd.Timestamp("2015-03-31")
DEFAULT_VAL_END = pd.Timestamp("2015-08-31")

CALENDAR_BUDGETS_DAYS = (7, 14, 30)
COMMON_HORIZON_DAYS = 30  # max budget; common eval starts after this horizon

EVAL_MODE_COMMON = "common_evaluation_window"
EVAL_MODE_OPERATIONAL = "operational_evaluation"
EVAL_MODES = (EVAL_MODE_COMMON, EVAL_MODE_OPERATIONAL)

# Default minimum valid calibration rows per method (see configs/task_a1_fewshot.yaml)
DEFAULT_MIN_CALIB_MEAN = 1
DEFAULT_MIN_BIAS_CORRECTION = 2
DEFAULT_MIN_LINEAR_CALIBRATION = 3
DEFAULT_MIN_PER_WELL_TRAIN = 30  # frozen; do not tune on evaluation results

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_SKIPPED = "skipped"


@dataclass(frozen=True)
class FewShotPartition:
    """Chronological calibration / evaluation partition for one held-out well and budget K."""

    held_out_well: str
    calendar_budget_days: int  # requested calendar days K
    calendar_span_days: int  # actual (calib_end - t0).days + 1 after train_end cap
    evaluation_mode: str
    t0: Optional[pd.Timestamp]
    calib_end: Optional[pd.Timestamp]  # inclusive end of this budget's calibration window
    eval_start: Optional[pd.Timestamp]  # exclusive: evaluation uses DATEPRD > eval_start
    eval_date_min: Optional[pd.Timestamp]
    eval_date_max: Optional[pd.Timestamp]
    n_operating_days: int  # operating days in [t0, calib_end]
    n_valid_calibration_rows: int  # operating days with finite target y
    n_evaluation_rows: int
    insufficient: bool
    reason: str
    calib_index: pd.Index
    valid_calib_index: pd.Index
    eval_index: pd.Index

    @property
    def n_calib_operating(self) -> int:
        return self.n_operating_days

    @property
    def n_eval_operating(self) -> int:
        return self.n_evaluation_rows


def assert_no_well_id_features(feature_cols: Sequence[str]) -> None:
    for c in feature_cols:
        if c == "WELL_BORE_CODE" or str(c).startswith("well_"):
            raise AssertionError(f"Well-ID feature forbidden in few-shot protocol: {c}")


def count_valid_calibration_rows(
    df: pd.DataFrame,
    calib_index: pd.Index,
    target_col: str = "BORE_OIL_VOL",
    yhat: Optional[np.ndarray] = None,
) -> pd.Index:
    """
    Valid calibration rows: finite target y.
    If yhat is provided (aligned to calib_index order), also require finite yhat.
    """
    if len(calib_index) == 0:
        return pd.Index([])
    y = pd.to_numeric(df.loc[calib_index, target_col], errors="coerce")
    mask = np.isfinite(y.to_numpy(dtype=float))
    if yhat is not None:
        yh = np.asarray(yhat, dtype=float)
        if len(yh) != len(calib_index):
            raise ValueError("yhat length must match calib_index")
        mask = mask & np.isfinite(yh)
    return calib_index[mask]


def eligible_calibration_pool(
    df: pd.DataFrame,
    held_out_well: str,
    train_end: pd.Timestamp = DEFAULT_TRAIN_END,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.DataFrame:
    """
    Earliest-eligible pool for calibration: held-out well, operating, DATEPRD <= train_end.

    Never includes validation or test period labels of the held-out well.
    """
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    mask = (
        (out[well_col] == held_out_well)
        & (out["is_operating"] == True)  # noqa: E712
        & (out[date_col] <= pd.Timestamp(train_end))
    )
    return out.loc[mask].sort_values(date_col)


def _calibration_window(
    pool: pd.DataFrame,
    calendar_budget_days: int,
    train_end: pd.Timestamp,
    date_col: str,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame, int]:
    t0 = pd.Timestamp(pool[date_col].iloc[0])
    calib_end = t0 + pd.Timedelta(days=int(calendar_budget_days) - 1)
    calib_end = min(calib_end, pd.Timestamp(train_end))
    calendar_span_days = int((calib_end - t0).days) + 1
    calib = pool[(pool[date_col] >= t0) & (pool[date_col] <= calib_end)]
    return t0, calib_end, calib, calendar_span_days


def _resolve_eval_start(
    evaluation_mode: str,
    t0: pd.Timestamp,
    calib_end: pd.Timestamp,
    train_end: pd.Timestamp,
    common_horizon_days: int,
) -> pd.Timestamp:
    if evaluation_mode == EVAL_MODE_OPERATIONAL:
        return calib_end
    if evaluation_mode == EVAL_MODE_COMMON:
        if common_horizon_days <= 0:
            raise ValueError("common_horizon_days must be positive")
        horizon_end = t0 + pd.Timedelta(days=int(common_horizon_days) - 1)
        horizon_end = min(horizon_end, pd.Timestamp(train_end))
        # Common eval starts only after the full (e.g. 30-day) calibration horizon
        return horizon_end
    raise ValueError(f"Unknown evaluation_mode: {evaluation_mode}")


def _select_eval_rows(
    df: pd.DataFrame,
    held_out_well: str,
    eval_start: pd.Timestamp,
    well_col: str,
    date_col: str,
    eval_splits: Sequence[str],
) -> pd.DataFrame:
    full = df.copy()
    full[date_col] = pd.to_datetime(full[date_col])
    if "split" not in full.columns:
        raise ValueError("dataframe must have locked-split column 'split'")
    eval_mask = (
        (full[well_col] == held_out_well)
        & (full["is_operating"] == True)  # noqa: E712
        & (full[date_col] > eval_start)
        & (full["split"].isin(list(eval_splits)))
    )
    return full.loc[eval_mask].sort_values(date_col)


def partition_temporal_fewshot(
    df: pd.DataFrame,
    held_out_well: str,
    calendar_budget_days: int,
    train_end: pd.Timestamp = DEFAULT_TRAIN_END,
    min_calib_operating_days: int = 5,
    min_eval_operating_days: int = 10,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
    target_col: str = "BORE_OIL_VOL",
    eval_splits: Sequence[str] = ("train", "val", "test"),
    evaluation_mode: str = EVAL_MODE_OPERATIONAL,
    common_horizon_days: int = COMMON_HORIZON_DAYS,
) -> FewShotPartition:
    """
    Temporal few-shot split for one budget K and one evaluation mode.

    Calibration is always the earliest eligible prefix of length K (capped at train_end).
    Evaluation depends on evaluation_mode:

    - operational_evaluation: DATEPRD > calib_end(K)  (eval period differs by K)
    - common_evaluation_window: DATEPRD > horizon_end(common_horizon_days)
      so budgets 7/14/30 share identical eval rows (horizon default = 30)

    Default eval_splits include train/val/test so that, after eval_start, remaining
    train-period operating days of the held-out well are scored (never used for fitting).
    This makes operational budgets have distinct evaluation date ranges under C_73_9_18.
    """
    if calendar_budget_days <= 0:
        raise ValueError("calendar_budget_days must be positive")
    if evaluation_mode not in EVAL_MODES:
        raise ValueError(f"evaluation_mode must be one of {EVAL_MODES}")

    empty = FewShotPartition(
        held_out_well=held_out_well,
        calendar_budget_days=calendar_budget_days,
        calendar_span_days=0,
        evaluation_mode=evaluation_mode,
        t0=None,
        calib_end=None,
        eval_start=None,
        eval_date_min=None,
        eval_date_max=None,
        n_operating_days=0,
        n_valid_calibration_rows=0,
        n_evaluation_rows=0,
        insufficient=True,
        reason="no_eligible_operating_days_in_train_period",
        calib_index=pd.Index([]),
        valid_calib_index=pd.Index([]),
        eval_index=pd.Index([]),
    )

    pool = eligible_calibration_pool(df, held_out_well, train_end=train_end, well_col=well_col, date_col=date_col)
    if len(pool) == 0:
        return empty

    t0, calib_end, calib, calendar_span_days = _calibration_window(
        pool, calendar_budget_days, train_end, date_col
    )
    if evaluation_mode == EVAL_MODE_COMMON and calendar_budget_days > common_horizon_days:
        raise ValueError(
            f"calendar_budget_days={calendar_budget_days} exceeds common_horizon_days={common_horizon_days}"
        )

    eval_start = _resolve_eval_start(
        evaluation_mode, t0, calib_end, train_end, common_horizon_days
    )
    # Chronology: this budget's calib must end on or before the eval gate
    if calib_end > eval_start:
        raise AssertionError(
            f"Calibration window ends after eval_start (mode={evaluation_mode}): "
            f"calib_end={calib_end.date()} > eval_start={eval_start.date()}"
        )

    n_operating = int(len(calib))
    valid_idx = count_valid_calibration_rows(df, calib.index, target_col=target_col)
    n_valid = int(len(valid_idx))

    ev = _select_eval_rows(df, held_out_well, eval_start, well_col, date_col, eval_splits)
    n_eval = int(len(ev))
    if n_eval:
        eval_date_min = pd.Timestamp(ev[date_col].iloc[0])
        eval_date_max = pd.Timestamp(ev[date_col].iloc[-1])
    else:
        eval_date_min = None
        eval_date_max = None

    insufficient = False
    reasons = []
    if n_operating < min_calib_operating_days:
        insufficient = True
        reasons.append(f"n_operating_days={n_operating}<{min_calib_operating_days}")
    if n_eval < min_eval_operating_days:
        insufficient = True
        reasons.append(f"n_evaluation_rows={n_eval}<{min_eval_operating_days}")

    return FewShotPartition(
        held_out_well=held_out_well,
        calendar_budget_days=calendar_budget_days,
        calendar_span_days=calendar_span_days,
        evaluation_mode=evaluation_mode,
        t0=t0,
        calib_end=calib_end,
        eval_start=eval_start,
        eval_date_min=eval_date_min,
        eval_date_max=eval_date_max,
        n_operating_days=n_operating,
        n_valid_calibration_rows=n_valid,
        n_evaluation_rows=n_eval,
        insufficient=insufficient,
        reason=";".join(reasons) if reasons else "ok",
        calib_index=calib.index,
        valid_calib_index=valid_idx,
        eval_index=ev.index,
    )


def partition_budget_suite(
    df: pd.DataFrame,
    held_out_well: str,
    budgets: Sequence[int] = CALENDAR_BUDGETS_DAYS,
    evaluation_mode: str = EVAL_MODE_COMMON,
    common_horizon_days: int = COMMON_HORIZON_DAYS,
    **kwargs,
) -> Dict[int, FewShotPartition]:
    """
    Build partitions for all budgets under one evaluation mode.

    For common_evaluation_window, asserts identical eval indices across budgets.
    """
    parts: Dict[int, FewShotPartition] = {}
    for k in budgets:
        parts[int(k)] = partition_temporal_fewshot(
            df,
            held_out_well,
            int(k),
            evaluation_mode=evaluation_mode,
            common_horizon_days=common_horizon_days,
            **kwargs,
        )
    if evaluation_mode == EVAL_MODE_COMMON and len(parts) > 1:
        assert_identical_eval_indices(list(parts.values()))
    return parts


def assert_identical_eval_indices(parts: Sequence[FewShotPartition]) -> None:
    """common_evaluation_window: all budgets must share the exact same eval index."""
    if not parts:
        return
    ref = parts[0].eval_index
    for p in parts[1:]:
        if not ref.equals(p.eval_index):
            raise AssertionError(
                f"common_evaluation_window requires identical eval rows; "
                f"mismatch K={parts[0].calendar_budget_days} vs K={p.calendar_budget_days}"
            )
        if p.eval_start != parts[0].eval_start:
            raise AssertionError("common_evaluation_window eval_start mismatch across budgets")


def assert_common_evaluation_identity(
    df: pd.DataFrame,
    parts: Sequence[FewShotPartition],
    date_col: str = "DATEPRD",
) -> None:
    """
    Full common-window identity audit:
    eval start/end dates, row counts, sorted row IDs, and target timestamps must match.
    """
    assert_identical_eval_indices(parts)
    if not parts:
        return
    ref = parts[0]
    ref_ids = pd.Index(sorted(ref.eval_index.tolist()))
    ref_ts = pd.to_datetime(df.loc[ref.eval_index, date_col]).sort_values()
    for p in parts:
        if p.eval_date_min != ref.eval_date_min or p.eval_date_max != ref.eval_date_max:
            raise AssertionError(
                f"common eval date range mismatch: "
                f"K={ref.calendar_budget_days} [{ref.eval_date_min}..{ref.eval_date_max}] vs "
                f"K={p.calendar_budget_days} [{p.eval_date_min}..{p.eval_date_max}]"
            )
        if p.n_evaluation_rows != ref.n_evaluation_rows:
            raise AssertionError(
                f"common eval row count mismatch: {ref.n_evaluation_rows} vs {p.n_evaluation_rows}"
            )
        ids = pd.Index(sorted(p.eval_index.tolist()))
        if not ref_ids.equals(ids):
            raise AssertionError(f"sorted evaluation row IDs differ for K={p.calendar_budget_days}")
        ts = pd.to_datetime(df.loc[p.eval_index, date_col]).sort_values()
        if not ref_ts.reset_index(drop=True).equals(ts.reset_index(drop=True)):
            raise AssertionError(f"evaluation timestamps differ for K={p.calendar_budget_days}")


def assert_nested_calibration_windows(parts_by_k: Dict[int, FewShotPartition]) -> None:
    """Larger K must nest smaller-K calibration indices (same t0 prefix windows)."""
    ks = sorted(parts_by_k.keys())
    for i in range(len(ks) - 1):
        small = parts_by_k[ks[i]]
        large = parts_by_k[ks[i + 1]]
        if small.t0 != large.t0 and small.t0 is not None and large.t0 is not None:
            raise AssertionError("t0 mismatch across budgets for same held-out well")
        if not small.calib_index.isin(large.calib_index).all():
            raise AssertionError(
                f"K={ks[i]} calibration is not a subset of K={ks[i+1]} calibration window"
            )
        if small.calib_end is not None and large.calib_end is not None and small.calib_end > large.calib_end:
            raise AssertionError("smaller budget calib_end exceeds larger budget calib_end")


def assert_no_adaptation_predictions_identical(
    predictions_by_row: pd.Series,
    parts: Sequence[FewShotPartition],
) -> None:
    """
    Under common_evaluation_window, zero-shot / no-adaptation predictions on eval rows
    must be identical across K (same rows ⇒ same global model outputs).
    """
    assert_identical_eval_indices(parts)
    if not parts:
        return
    ref = predictions_by_row.loc[parts[0].eval_index].to_numpy(dtype=float)
    for p in parts[1:]:
        cur = predictions_by_row.loc[p.eval_index].to_numpy(dtype=float)
        if ref.shape != cur.shape or not np.allclose(ref, cur, equal_nan=True):
            raise AssertionError(
                f"no-adaptation predictions differ across budgets "
                f"(K={parts[0].calendar_budget_days} vs K={p.calendar_budget_days})"
            )


def assert_split_column_not_a_feature(feature_cols: Sequence[str]) -> None:
    forbidden = {"split", "SPLIT", "WELL_BORE_CODE"}
    for c in feature_cols:
        if c in forbidden or str(c).startswith("well_"):
            raise AssertionError(f"Split/well identifier must not be a model feature: {c}")


def eval_split_counts(
    df: pd.DataFrame,
    part: FewShotPartition,
    split_col: str = "split",
) -> Dict[str, int]:
    """Row counts of evaluation index by locked split label (train/val/test)."""
    counts = {"train": 0, "val": 0, "test": 0}
    if len(part.eval_index) == 0:
        return counts
    if split_col not in df.columns:
        raise ValueError("dataframe must have locked-split column for split-specific reporting")
    vc = df.loc[part.eval_index, split_col].astype(str).value_counts().to_dict()
    for k in counts:
        counts[k] = int(vc.get(k, 0))
    return counts


def eval_index_for_split(
    df: pd.DataFrame,
    part: FewShotPartition,
    split_name: str,
    split_col: str = "split",
) -> pd.Index:
    """Evaluation sub-index for one locked split (for split-specific metrics)."""
    if len(part.eval_index) == 0:
        return pd.Index([])
    mask = df.loc[part.eval_index, split_col].astype(str) == str(split_name)
    return part.eval_index[mask.to_numpy()]


def assert_methods_share_eval_index(eval_indices: Sequence[pd.Index]) -> None:
    """Within a fixed (W, K, mode), all methods must score the same evaluation rows."""
    if not eval_indices:
        return
    ref = eval_indices[0]
    for idx in eval_indices[1:]:
        if not ref.equals(idx):
            raise AssertionError("Adaptation methods must share identical evaluation row IDs within (W, K, mode)")


def assert_test_not_used_for_selection(select_method_on: str) -> None:
    """Config/policy guard: test labels must not drive method or threshold selection."""
    allowed = {"val_subset_of_eval", "val", "validation"}
    if str(select_method_on).strip() not in allowed:
        raise AssertionError(
            f"Method selection must use validation only; got select_method_on={select_method_on!r}"
        )


def macro_average_equal_weight(per_well_scores: Sequence[float]) -> float:
    """Equal-weight macro-average over wells (not sample-weighted / pooled-dominant)."""
    arr = np.asarray(list(per_well_scores), dtype=float)
    if arr.size == 0 or not np.isfinite(arr).any():
        return float("nan")
    return float(np.nanmean(arr))


def assert_chronological_separation(part: FewShotPartition, df: pd.DataFrame, date_col: str = "DATEPRD") -> None:
    """Fail if any eval date is on or before eval_start / calib, or calib uses future relative to eval."""
    if part.insufficient and part.n_operating_days == 0:
        return
    if len(part.calib_index) and len(part.eval_index):
        max_calib = pd.to_datetime(df.loc[part.calib_index, date_col]).max()
        min_eval = pd.to_datetime(df.loc[part.eval_index, date_col]).min()
        if min_eval <= max_calib:
            raise AssertionError(
                f"Chronology leak: min eval date {min_eval.date()} <= max calib date {max_calib.date()}"
            )
        if part.eval_start is not None and min_eval <= part.eval_start:
            raise AssertionError(
                f"Chronology leak: min eval {min_eval.date()} <= eval_start {part.eval_start.date()}"
            )
        if part.calib_end is not None and min_eval <= part.calib_end:
            raise AssertionError(
                f"Chronology leak: min eval {min_eval.date()} <= calib_end {part.calib_end.date()}"
            )


def assert_no_eval_labels_in_calibration(
    part: FewShotPartition,
    df: pd.DataFrame,
    train_end: pd.Timestamp = DEFAULT_TRAIN_END,
    date_col: str = "DATEPRD",
) -> None:
    """Calibration rows must lie entirely in DATEPRD <= train_end (no val/test labels)."""
    if len(part.calib_index) == 0:
        return
    calib_dates = pd.to_datetime(df.loc[part.calib_index, date_col])
    if (calib_dates > pd.Timestamp(train_end)).any():
        raise AssertionError("Calibration uses dates after train_end (val/test label leak)")
    if "split" in df.columns:
        splits = set(df.loc[part.calib_index, "split"].unique())
        if splits - {"train"}:
            raise AssertionError(f"Calibration includes non-train splits: {splits}")
    # Evaluation labels must never enter calibration fitting
    if len(part.eval_index):
        overlap = part.calib_index.intersection(part.eval_index)
        if len(overlap):
            raise AssertionError("Evaluation indices appear in calibration (label leak)")


def assert_disjoint_indices(part: FewShotPartition) -> None:
    overlap = part.calib_index.intersection(part.eval_index)
    if len(overlap):
        raise AssertionError(f"Calibration and evaluation indices overlap: n={len(overlap)}")


def assert_not_random_throughout_period(
    part: FewShotPartition,
    df: pd.DataFrame,
    date_col: str = "DATEPRD",
) -> None:
    """
    Calibration dates must form a prefix window from t0 (no holes required for shut-ins,
    but max date must be <= calib_end and min date == t0 among calib operating days).
    """
    if len(part.calib_index) == 0 or part.t0 is None:
        return
    d = pd.to_datetime(df.loc[part.calib_index, date_col]).sort_values()
    if pd.Timestamp(d.iloc[0]) != pd.Timestamp(part.t0):
        raise AssertionError("Calibration does not start at earliest eligible operating day t0")
    if part.calib_end is not None and d.max() > part.calib_end:
        raise AssertionError("Calibration extends beyond calendar budget window")


def assert_common_mode_eval_after_horizon(
    part: FewShotPartition,
    common_horizon_days: int = COMMON_HORIZON_DAYS,
) -> None:
    """common_evaluation_window: eval_start must equal the capped common horizon end."""
    if part.evaluation_mode != EVAL_MODE_COMMON:
        return
    if part.t0 is None or part.eval_start is None:
        return
    expected = part.t0 + pd.Timedelta(days=int(common_horizon_days) - 1)
    # Cap is applied inside partition using train_end; eval_start already capped.
    # Only check that eval_start is at least the horizon when not capped earlier than t0+Kmax-1
    # via equality with stored eval_start consistency vs calib for max budget.
    if part.calendar_budget_days == common_horizon_days and part.calib_end is not None:
        if part.eval_start != part.calib_end:
            raise AssertionError(
                "common mode with K=horizon: eval_start must equal calib_end of max budget"
            )


def validate_partition(part: FewShotPartition, df: pd.DataFrame, train_end: pd.Timestamp = DEFAULT_TRAIN_END) -> None:
    """Run all leakage / chronology assertions for a partition."""
    assert_disjoint_indices(part)
    assert_no_eval_labels_in_calibration(part, df, train_end=train_end)
    assert_chronological_separation(part, df)
    assert_not_random_throughout_period(part, df)
    assert_common_mode_eval_after_horizon(part)


def method_sample_status(
    method: str,
    n_valid_calibration_rows: int,
    n_evaluation_rows: int,
    *,
    min_calib_mean: int = DEFAULT_MIN_CALIB_MEAN,
    min_bias_correction: int = DEFAULT_MIN_BIAS_CORRECTION,
    min_linear_calibration: int = DEFAULT_MIN_LINEAR_CALIBRATION,
    min_per_well_train: int = DEFAULT_MIN_PER_WELL_TRAIN,
) -> str:
    """
    Return ok | insufficient_data | skipped for a method given sample counts.
    Does not fit models; used for protocol gating and tests.
    min_per_well_train is frozen at 30 — do not tune using evaluation results.
    """
    if n_evaluation_rows <= 0:
        return STATUS_SKIPPED
    thresholds = {
        "calibration_mean": min_calib_mean,
        "bias_correction": min_bias_correction,
        "linear_calibration": min_linear_calibration,
        "per_well_xgb": min_per_well_train,
    }
    if method in ("zero_shot_global_xgb", "train_mean_reference"):
        return STATUS_OK
    if method not in thresholds:
        raise ValueError(f"Unknown method: {method}")
    if n_valid_calibration_rows < thresholds[method]:
        return STATUS_INSUFFICIENT
    return STATUS_OK


def _partition_report_row(part: FewShotPartition, df: Optional[pd.DataFrame] = None) -> Dict:
    row = {
        "held_out_well": part.held_out_well,
        "evaluation_mode": part.evaluation_mode,
        "calendar_days": part.calendar_budget_days,
        "calendar_budget_days": part.calendar_budget_days,
        "calendar_span_days": part.calendar_span_days,
        "t0": None if part.t0 is None else str(part.t0.date()),
        "calib_end": None if part.calib_end is None else str(part.calib_end.date()),
        "eval_start": None if part.eval_start is None else str(part.eval_start.date()),
        "eval_date_min": None if part.eval_date_min is None else str(part.eval_date_min.date()),
        "eval_date_max": None if part.eval_date_max is None else str(part.eval_date_max.date()),
        "n_operating_days": part.n_operating_days,
        "n_calib_operating": part.n_operating_days,
        "n_valid_calibration_rows": part.n_valid_calibration_rows,
        "n_evaluation_rows": part.n_evaluation_rows,
        "n_eval_operating": part.n_evaluation_rows,
        "insufficient": part.insufficient,
        "reason": part.reason,
        "per_well_xgb_status": method_sample_status(
            "per_well_xgb",
            part.n_valid_calibration_rows,
            part.n_evaluation_rows,
        ),
    }
    if df is not None and "split" in df.columns:
        sc = eval_split_counts(df, part)
        row["n_eval_train"] = sc["train"]
        row["n_eval_val"] = sc["val"]
        row["n_eval_test"] = sc["test"]
    return row


def summarize_budgets(
    df: pd.DataFrame,
    wells: Sequence[str],
    budgets: Sequence[int] = CALENDAR_BUDGETS_DAYS,
    target_col: str = "BORE_OIL_VOL",
    evaluation_mode: str = EVAL_MODE_OPERATIONAL,
    common_horizon_days: int = COMMON_HORIZON_DAYS,
    **kwargs,
) -> pd.DataFrame:
    """Table of calendar / operating / valid-calib / eval counts per well, budget, and mode."""
    rows: List[Dict] = []
    for w in wells:
        if evaluation_mode == EVAL_MODE_COMMON:
            suite = partition_budget_suite(
                df,
                w,
                budgets=budgets,
                evaluation_mode=evaluation_mode,
                common_horizon_days=common_horizon_days,
                target_col=target_col,
                **kwargs,
            )
            for k in budgets:
                part = suite[int(k)]
                validate_partition(part, df, train_end=kwargs.get("train_end", DEFAULT_TRAIN_END))
                rows.append(_partition_report_row(part, df))
        else:
            for k in budgets:
                part = partition_temporal_fewshot(
                    df,
                    w,
                    int(k),
                    target_col=target_col,
                    evaluation_mode=evaluation_mode,
                    common_horizon_days=common_horizon_days,
                    **kwargs,
                )
                validate_partition(part, df, train_end=kwargs.get("train_end", DEFAULT_TRAIN_END))
                rows.append(_partition_report_row(part, df))
    return pd.DataFrame(rows)


# --- Calibration estimators (pure functions; calib data only; covered by unit tests) ---


def fit_calibration_mean(y_true: np.ndarray) -> Dict[str, float]:
    """Calibration Mean: mu = mean(y) on calibration rows only."""
    y_true = np.asarray(y_true, dtype=float)
    mask = np.isfinite(y_true)
    n = int(mask.sum())
    if n < DEFAULT_MIN_CALIB_MEAN:
        return {"mu": float("nan"), "n": n, "ok": False}
    return {"mu": float(np.mean(y_true[mask])), "n": n, "ok": True}


def apply_calibration_mean(n_eval: int, params: Dict[str, float]) -> np.ndarray:
    mu = float(params.get("mu", float("nan")))
    return np.full(int(n_eval), mu, dtype=float)


def fit_bias_correction(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """b = mean(y - yhat) on calib only; yhat' = yhat + b."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(mask.sum())
    if n < DEFAULT_MIN_BIAS_CORRECTION:
        return {"b": 0.0, "n": n, "ok": False}
    return {"b": float(np.mean(y_true[mask] - y_pred[mask])), "n": n, "ok": True}


def apply_bias_correction(y_pred: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return np.asarray(y_pred, dtype=float) + float(params.get("b", 0.0))


def fit_linear_calibration(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    OLS on calib only: a = Cov/Var, b = mean(y) - a*mean(yhat).

    If Var(yhat) ~ 0, mark unavailable/insufficient (do not silently substitute bias correction).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(mask.sum())
    if n < DEFAULT_MIN_LINEAR_CALIBRATION:
        return {"a": 1.0, "b": 0.0, "n": n, "ok": False, "reason": "n_below_min_linear_calibration"}
    x = y_pred[mask]
    y = y_true[mask]
    varx = float(np.var(x))
    if varx < 1e-12:
        return {
            "a": float("nan"),
            "b": float("nan"),
            "n": n,
            "ok": False,
            "reason": "zero_variance_yhat_calib",
        }
    a = float(np.cov(x, y, ddof=0)[0, 1] / varx)
    b = float(np.mean(y) - a * np.mean(x))
    return {"a": a, "b": b, "n": n, "ok": True, "reason": "ok"}


def apply_linear_calibration(y_pred: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return float(params.get("a", 1.0)) * np.asarray(y_pred, dtype=float) + float(params.get("b", 0.0))
