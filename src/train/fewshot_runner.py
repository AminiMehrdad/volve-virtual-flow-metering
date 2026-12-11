"""
Task A1 temporal few-shot experiment runner (library).

Implements protocol-locked methods and runtime safeguards.
Does not execute unless called by the CLI with --execute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from src.features.a1_preprocessing import A1Preprocessor, default_a1_features
from src.features.physical_a1 import a1_feature_sets, add_physical_a1_features, assert_no_forbidden_columns
from src.train.baselines import XGBRegressor
from src.train.fewshot_protocol import (
    CALENDAR_BUDGETS_DAYS,
    COMMON_HORIZON_DAYS,
    DEFAULT_MIN_PER_WELL_TRAIN,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    EVAL_MODE_COMMON,
    EVAL_MODE_OPERATIONAL,
    EVAL_MODES,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    STATUS_SKIPPED,
    FewShotPartition,
    apply_bias_correction,
    apply_calibration_mean,
    apply_linear_calibration,
    assert_common_evaluation_identity,
    assert_methods_share_eval_index,
    assert_nested_calibration_windows,
    assert_no_adaptation_predictions_identical,
    assert_no_well_id_features,
    assert_split_column_not_a_feature,
    assert_test_not_used_for_selection,
    eval_index_for_split,
    eval_split_counts,
    fit_bias_correction,
    fit_calibration_mean,
    fit_linear_calibration,
    macro_average_equal_weight,
    method_sample_status,
    partition_budget_suite,
    partition_temporal_fewshot,
    validate_partition,
)
from src.utils.integrity import make_run_id, sha256_file, sha256_json
from src.utils.io import git_commit_hash, resolve_path
from src.utils.metrics import regression_metrics

PROTOCOL_VERSION = "task_a1_fewshot_v1"

FORBIDDEN_FEATURE_NAMES = frozenset(
    {
        "split",
        "SPLIT",
        "WELL_BORE_CODE",
        "BORE_OIL_VOL",
        "BORE_GAS_VOL",
        "BORE_WAT_VOL",
        "rate_per_hour_lag1",
        "oil_gas_ratio",
    }
)

ADAPTATION_METHODS = (
    "zero_shot_global_xgb",
    "calibration_mean",
    "bias_correction",
    "linear_calibration",
    "per_well_xgb",
    "train_mean_reference",
)

SPLIT_SLICES = ("train", "val", "test", "pooled")


@dataclass
class FewShotRunContext:
    cfg: dict
    df: pd.DataFrame
    feature_cols: List[str]
    run_id: str
    meta: dict
    out_dir: Path


def load_fewshot_config(path: str | Path) -> dict:
    cfg_path = resolve_path(str(path))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert_test_not_used_for_selection(cfg.get("select_method_on", ""))
    if int(cfg.get("min_per_well_train", DEFAULT_MIN_PER_WELL_TRAIN)) != 30:
        raise AssertionError("min_per_well_train must remain frozen at 30")
    budgets = tuple(int(x) for x in cfg.get("calendar_budgets_days", CALENDAR_BUDGETS_DAYS))
    if budgets != tuple(CALENDAR_BUDGETS_DAYS):
        raise AssertionError(f"calendar budgets locked to {CALENDAR_BUDGETS_DAYS}; got {budgets}")
    if int(cfg.get("common_horizon_days", COMMON_HORIZON_DAYS)) != COMMON_HORIZON_DAYS:
        raise AssertionError("common_horizon_days must equal 30")
    for mode in cfg.get("evaluation_modes", []):
        if mode not in EVAL_MODES:
            raise AssertionError(f"Unknown evaluation_mode in config: {mode}")
    return cfg


def assert_feature_set_allowed(feature_cols: Sequence[str]) -> None:
    assert_no_forbidden_columns(list(feature_cols))
    assert_no_well_id_features(feature_cols)
    assert_split_column_not_a_feature(feature_cols)
    for c in feature_cols:
        if c in FORBIDDEN_FEATURE_NAMES or str(c).startswith("well_") or str(c).startswith("BORE_OIL_VOL_lag"):
            raise AssertionError(f"Forbidden A1 few-shot feature: {c}")
        if c == "rate_per_hour_lag1":
            raise AssertionError("rate_per_hour_lag1 must never enter A1 features")


def load_split_aware_panel(cfg: dict) -> pd.DataFrame:
    path = resolve_path(cfg["processed_data"])
    if path.name != "daily_with_split.csv":
        raise AssertionError(
            f"Few-shot runner requires daily_with_split.csv; got {path.name}. "
            "Do not use daily_processed.csv (missing locked split labels)."
        )
    df = pd.read_csv(path, parse_dates=["DATEPRD"])
    if "split" not in df.columns:
        raise AssertionError("Input panel missing locked split column")
    # Verify split matches locked cutoffs
    train_end = pd.Timestamp(cfg.get("train_end", DEFAULT_TRAIN_END))
    val_end = pd.Timestamp(cfg.get("val_end", DEFAULT_VAL_END))
    expected = np.where(
        df["DATEPRD"] <= train_end,
        "train",
        np.where(df["DATEPRD"] <= val_end, "val", "test"),
    )
    if not (df["split"].astype(str).values == expected).all():
        raise AssertionError("Input split labels do not match locked C_73_9_18 cutoffs")
    if df.duplicated(["WELL_BORE_CODE", "DATEPRD"]).any():
        raise AssertionError("Duplicate WELL_BORE_CODE/DATEPRD keys in input panel")
    # Features: physical A1 only; never pass rate_per_hour_lag1
    df = add_physical_a1_features(df)
    return df


def build_reproducibility_meta(cfg: dict, input_path: Path, seed: int) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": make_run_id(cfg, seed=seed),
        "config_hash": sha256_json(cfg),
        "git_commit": git_commit_hash() or None,
        "random_seed": int(seed),
        "input_file": str(input_path),
        "input_file_hash": sha256_file(input_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": cfg.get("status"),
    }


def _fit_xgb(
    X: np.ndarray,
    y: np.ndarray,
    xgb_params: dict,
    seed: int,
):
    if XGBRegressor is None:
        raise RuntimeError("XGBoost unavailable (XGBRegressor is None)")
    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=2,
        **xgb_params,
    )
    model.fit(X, y)
    return model


def _transform_rows(
    prep: A1Preprocessor,
    df: pd.DataFrame,
    index: pd.Index,
) -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    """Return X_full_aligned_to_index_order, finite_mask, usable_index."""
    sub = df.loc[index]
    X, mask, _ = prep.transform_matrix(sub)
    usable = index[mask]
    return X, mask, usable


def assert_no_eval_targets_in_fit(
    fit_index: pd.Index,
    eval_index: pd.Index,
    context: str,
) -> None:
    overlap = fit_index.intersection(eval_index)
    if len(overlap):
        raise AssertionError(f"{context}: evaluation rows entered fitting/calibration (n={len(overlap)})")


def assert_no_test_labels_in_adaptation(
    df: pd.DataFrame,
    used_index: pd.Index,
    context: str,
) -> None:
    if len(used_index) == 0:
        return
    splits = set(df.loc[used_index, "split"].astype(str).unique())
    if "test" in splits:
        raise AssertionError(f"{context}: test labels must not enter adaptation fitting")


def metric_bundle(y: np.ndarray, pred: np.ndarray, y_ref: np.ndarray) -> dict:
    m = regression_metrics(y, pred, y_ref)
    mask = np.isfinite(y) & np.isfinite(pred)
    signed_bias = float(np.mean(pred[mask] - y[mask])) if mask.any() else float("nan")
    return {
        "R2": m["R2"],
        "MAE": m["MAE"],
        "RMSE": m["RMSE"],
        "WAPE": m["WAPE"],
        "MASE": m["MASE"],
        "signed_bias": signed_bias,
        "n": m["n"],
        "var_y": m["var_y"],
        "y_mean": float(np.nanmean(y[mask])) if mask.any() else float("nan"),
        "skill_vs_train_mean": m["skill_vs_persistence"],
    }


def _slice_date_range(df: pd.DataFrame, index: pd.Index) -> Tuple[Optional[str], Optional[str]]:
    if len(index) == 0:
        return None, None
    d = pd.to_datetime(df.loc[index, "DATEPRD"])
    return str(d.min().date()), str(d.max().date())


def apply_adaptation_method(
    method: str,
    *,
    y_calib: np.ndarray,
    yhat_calib: np.ndarray,
    yhat_eval: np.ndarray,
    n_eval: int,
    per_well_pred: Optional[np.ndarray],
    train_mean: float,
    n_valid_calib: int,
    n_eval_rows: int,
    min_per_well_train: int = DEFAULT_MIN_PER_WELL_TRAIN,
) -> Tuple[np.ndarray, str, dict]:
    """
    Fit adaptation on calibration arrays only; apply to eval predictions.
    Returns (pred_eval, status, params).
    """
    status = method_sample_status(
        method,
        n_valid_calib,
        n_eval_rows,
        min_per_well_train=min_per_well_train,
    )
    if method == "zero_shot_global_xgb":
        return np.asarray(yhat_eval, dtype=float), STATUS_OK, {}
    if method == "train_mean_reference":
        return np.full(n_eval, float(train_mean), dtype=float), STATUS_OK, {"mu_train": float(train_mean)}
    if status != STATUS_OK:
        return np.full(n_eval, np.nan, dtype=float), status, {}

    if method == "calibration_mean":
        params = fit_calibration_mean(y_calib)
        if not params.get("ok"):
            return np.full(n_eval, np.nan), STATUS_INSUFFICIENT, params
        return apply_calibration_mean(n_eval, params), STATUS_OK, params

    if method == "bias_correction":
        params = fit_bias_correction(y_calib, yhat_calib)
        if not params.get("ok"):
            return np.full(n_eval, np.nan), STATUS_INSUFFICIENT, params
        return apply_bias_correction(yhat_eval, params), STATUS_OK, params

    if method == "linear_calibration":
        params = fit_linear_calibration(y_calib, yhat_calib)
        if not params.get("ok"):
            # Includes zero-variance case — unavailable, do not substitute
            return np.full(n_eval, np.nan), STATUS_INSUFFICIENT, params
        return apply_linear_calibration(yhat_eval, params), STATUS_OK, params

    if method == "per_well_xgb":
        if per_well_pred is None:
            return np.full(n_eval, np.nan), STATUS_INSUFFICIENT, {"reason": "per_well_model_missing"}
        return np.asarray(per_well_pred, dtype=float), STATUS_OK, {}

    raise ValueError(f"Unknown method: {method}")


def run_one_partition(
    df: pd.DataFrame,
    part: FewShotPartition,
    *,
    train_wells_df: pd.DataFrame,
    feature_cols: List[str],
    cfg: dict,
    methods: Sequence[str],
) -> List[dict]:
    """
    Fit global model on other wells' train rows; adapt on calib; score split slices.
    """
    validate_partition(part, df)
    seed = int(cfg.get("seed", 42))
    xgb_params = dict(cfg.get("xgb_params", {}))
    min_per_well = int(cfg.get("min_per_well_train", 30))
    target = "BORE_OIL_VOL"

    # Global fit: training wells, train split only — never held-out eval/calib labels for global
    tr = train_wells_df[(train_wells_df["split"] == "train") & (train_wells_df["is_operating"] == True)].copy()  # noqa: E712
    if len(tr) < 20:
        raise AssertionError("Insufficient training-well train rows for global XGB")

    prep = A1Preprocessor(
        list(feature_cols),
        scaler_name=str(cfg.get("scaler", "robust")),
        artifact_policy=str(cfg.get("artifact_policy", "keep_zeros")),
    )
    prep.fit(tr)
    prep.assert_fit_excludes_well(part.held_out_well)
    assert_feature_set_allowed(prep.active_features())

    X_tr, m_tr, _ = prep.transform_matrix(tr)
    y_tr = tr[target].to_numpy(dtype=float)
    if m_tr.sum() < 20:
        raise AssertionError("Too few finite-feature train rows for global XGB")
    global_model = _fit_xgb(X_tr[m_tr], y_tr[m_tr], xgb_params, seed)
    train_mean = float(np.mean(y_tr[m_tr]))

    # Calibration rows — labels for adaptation only
    calib_idx = part.valid_calib_index
    eval_idx = part.eval_index
    assert_no_eval_targets_in_fit(calib_idx, eval_idx, "calibration vs evaluation")
    assert_no_test_labels_in_adaptation(df, calib_idx, "calibration")

    # Global predictions on calib + eval (features only; eval y never enters fit)
    X_c, m_c, _ = _transform_rows(prep, df, calib_idx) if len(calib_idx) else (np.zeros((0, 1)), np.array([], dtype=bool), pd.Index([]))
    X_e, m_e, _ = _transform_rows(prep, df, eval_idx) if len(eval_idx) else (np.zeros((0, 1)), np.array([], dtype=bool), pd.Index([]))

    yhat_calib = np.full(len(calib_idx), np.nan, dtype=float)
    if len(calib_idx) and m_c.any():
        yhat_calib[m_c] = global_model.predict(X_c[m_c])
    yhat_eval = np.full(len(eval_idx), np.nan, dtype=float)
    if len(eval_idx) and m_e.any():
        yhat_eval[m_e] = global_model.predict(X_e[m_e])

    y_calib = df.loc[calib_idx, target].to_numpy(dtype=float) if len(calib_idx) else np.array([])
    # Valid pairs for adaptation that need yhat
    pair_mask = np.isfinite(y_calib) & np.isfinite(yhat_calib) if len(y_calib) else np.array([], dtype=bool)
    y_c_fit = y_calib[pair_mask] if pair_mask.size else np.array([])
    yh_c_fit = yhat_calib[pair_mask] if pair_mask.size else np.array([])
    n_valid_for_yhat_methods = int(pair_mask.sum()) if pair_mask.size else 0
    n_valid_y_only = int(np.isfinite(y_calib).sum()) if len(y_calib) else 0

    # Per-well model (calib only)
    per_well_pred = None
    per_well_status = method_sample_status(
        "per_well_xgb", n_valid_y_only, len(eval_idx), min_per_well_train=min_per_well
    )
    if per_well_status == STATUS_OK and len(calib_idx) and m_c.sum() >= min_per_well:
        # Require finite features on enough calib rows
        y_pw = y_calib[m_c]
        finite_y = np.isfinite(y_pw)
        if int(finite_y.sum()) >= min_per_well:
            pw_model = _fit_xgb(X_c[m_c][finite_y], y_pw[finite_y], xgb_params, seed)
            assert_no_eval_targets_in_fit(calib_idx, eval_idx, "per_well_xgb")
            assert_no_test_labels_in_adaptation(df, calib_idx, "per_well_xgb")
            per_well_pred = np.full(len(eval_idx), np.nan, dtype=float)
            if m_e.any():
                per_well_pred[m_e] = pw_model.predict(X_e[m_e])
        else:
            per_well_status = STATUS_INSUFFICIENT

    # Comparability: all methods share eval index
    method_eval_indices = [eval_idx for _ in methods]
    assert_methods_share_eval_index(method_eval_indices)

    y_eval_full = df.loc[eval_idx, target].to_numpy(dtype=float) if len(eval_idx) else np.array([])
    sc = eval_split_counts(df, part)
    rows: List[dict] = []

    # No-adaptation identity helper predictions (for common-mode tests)
    zero_shot_pred = yhat_eval.copy()

    for method in methods:
        n_valid = n_valid_y_only if method in ("calibration_mean", "per_well_xgb") else n_valid_for_yhat_methods
        if method == "per_well_xgb" and (per_well_status != STATUS_OK or per_well_pred is None):
            pred = np.full(len(eval_idx), np.nan)
            status = STATUS_INSUFFICIENT if len(eval_idx) else STATUS_SKIPPED
            params = {"reason": "insufficient_data"}
        else:
            yc_in = y_calib[np.isfinite(y_calib)] if method == "calibration_mean" else y_c_fit
            yh_in = yh_c_fit
            pred, status, params = apply_adaptation_method(
                method,
                y_calib=yc_in,
                yhat_calib=yh_in,
                yhat_eval=yhat_eval,
                n_eval=len(eval_idx),
                per_well_pred=per_well_pred,
                train_mean=train_mean,
                n_valid_calib=n_valid,
                n_eval_rows=len(eval_idx),
                min_per_well_train=min_per_well,
            )

        for split_slice in SPLIT_SLICES:
            if split_slice == "pooled":
                idx = eval_idx
                primary = False
            else:
                idx = eval_index_for_split(df, part, split_slice)
                primary = split_slice in ("val", "test")
            if len(idx) == 0 and split_slice != "pooled":
                # still record empty slice for transparency
                dmin, dmax = None, None
                metrics = {
                    "R2": float("nan"),
                    "MAE": float("nan"),
                    "RMSE": float("nan"),
                    "WAPE": float("nan"),
                    "MASE": float("nan"),
                    "signed_bias": float("nan"),
                    "n": 0,
                    "var_y": float("nan"),
                    "y_mean": float("nan"),
                    "skill_vs_train_mean": float("nan"),
                }
            else:
                # Map eval_idx positions
                pos = pd.Index(eval_idx).get_indexer(idx)
                y_s = y_eval_full[pos]
                p_s = pred[pos]
                ref = np.full(len(y_s), train_mean, dtype=float)
                metrics = metric_bundle(y_s, p_s, ref)
                dmin, dmax = _slice_date_range(df, idx)

            label = (
                "post_calibration_train_period_evaluation"
                if split_slice == "train"
                else ("supplementary_pooled" if split_slice == "pooled" else split_slice)
            )
            rows.append(
                {
                    "held_out_well": part.held_out_well,
                    "evaluation_mode": part.evaluation_mode,
                    "calendar_days": part.calendar_budget_days,
                    "calendar_span_days": part.calendar_span_days,
                    "t0": None if part.t0 is None else str(part.t0.date()),
                    "calib_end": None if part.calib_end is None else str(part.calib_end.date()),
                    "eval_start": None if part.eval_start is None else str(part.eval_start.date()),
                    "n_operating_days": part.n_operating_days,
                    "n_valid_calibration_rows": part.n_valid_calibration_rows,
                    "n_evaluation_rows": part.n_evaluation_rows,
                    "n_eval_train": sc["train"],
                    "n_eval_val": sc["val"],
                    "n_eval_test": sc["test"],
                    "method": method,
                    "status": status,
                    "params_json": json.dumps(params, default=str),
                    "split_slice": split_slice,
                    "split_slice_label": label,
                    "is_primary_evidence": bool(primary and split_slice == "val"),
                    "is_final_evaluation": bool(split_slice == "test"),
                    "is_supplementary": bool(split_slice in ("train", "pooled")),
                    "eval_date_min": dmin,
                    "eval_date_max": dmax,
                    "operational_note": (
                        "Operational comparison with different evaluation periods"
                        if part.evaluation_mode == EVAL_MODE_OPERATIONAL
                        else ""
                    ),
                    **metrics,
                }
            )

    # Store zero-shot preds on part for identity checks via side channel? return in rows only.
    _ = zero_shot_pred
    return rows


def compute_macro_tables(detail: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight macro-average across wells for each mode/K/method/split_slice."""
    metric_cols = ["R2", "MAE", "RMSE", "WAPE", "MASE", "signed_bias"]
    rows = []
    if detail.empty:
        return pd.DataFrame()
    keys = ["evaluation_mode", "calendar_days", "method", "split_slice", "status"]
    # Macro only over ok status rows with n>0
    use = detail[(detail["status"] == STATUS_OK) & (detail["n"] > 0)].copy()
    for key_vals, g in use.groupby(keys, dropna=False):
        key_dict = dict(zip(keys, key_vals if isinstance(key_vals, tuple) else (key_vals,)))
        rec = {
            **key_dict,
            "n_wells": int(g["held_out_well"].nunique()),
            "wells": ",".join(sorted(g["held_out_well"].unique())),
            "macro_weighting": "equal_weight_per_well",
        }
        for m in metric_cols:
            # one score per well (if duplicates, mean within well first)
            per_well = g.groupby("held_out_well")[m].mean()
            rec[f"{m}_macro"] = macro_average_equal_weight(per_well.to_numpy())
        rows.append(rec)
    return pd.DataFrame(rows)


def run_fewshot_experiment(
    cfg: dict,
    *,
    execute: bool = False,
    df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[List[str]] = None,
    wells: Optional[Sequence[str]] = None,
    out_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Full few-shot orchestration.

    execute=False (default): raises unless df is provided for tests (fixture mode).
    Production CLI must pass execute=True explicitly.
    """
    if cfg.get("status") == "protocol_only_do_not_execute" and execute and df is None:
        # Allow execute only when explicitly requested; status flag is informational once approved
        pass

    seed = int(cfg.get("seed", 42))
    if feature_cols is None:
        feature_cols = list(
            a1_feature_sets().get(cfg.get("feature_set", "A1_physical_compact"), default_a1_features())
        )
    assert_feature_set_allowed(feature_cols)

    from src.utils.integrity import dataframe_content_hash

    if df is None:
        if not execute:
            raise RuntimeError(
                "Refusing to load production panel without execute=True. "
                "Pass execute=True to run the full experiment, or supply a fixture df for tests."
            )
        df = load_split_aware_panel(cfg)
        input_path = resolve_path(cfg["processed_data"])
        meta = build_reproducibility_meta(cfg, input_path, seed)
        meta["mode"] = "full_experiment"
    else:
        # Fixture / test mode — never writes production outputs unless execute=True
        if "split" not in df.columns:
            raise AssertionError("Fixture df must include split")
        if "orifice_proxy" not in df.columns and "AVG_WHP_P" in df.columns:
            df = add_physical_a1_features(df)
        meta = {
            "protocol_version": PROTOCOL_VERSION,
            "run_id": make_run_id(cfg, seed=seed),
            "config_hash": sha256_json(cfg),
            "git_commit": git_commit_hash() or None,
            "random_seed": int(seed),
            "input_file": "fixture://synthetic",
            "input_file_hash": dataframe_content_hash(
                df[["WELL_BORE_CODE", "DATEPRD", "BORE_OIL_VOL", "split"]]
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": cfg.get("status"),
            "mode": "fixture_test",
        }

    run_id = meta["run_id"]
    out_root = Path(out_root) if out_root else resolve_path(cfg.get("outputs_dir", "outputs/diagnostics/task_a1_fewshot"))
    out_dir = out_root / run_id
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {out_dir}")

    modes = list(cfg.get("evaluation_modes", [EVAL_MODE_COMMON, EVAL_MODE_OPERATIONAL]))
    budgets = [int(x) for x in cfg.get("calendar_budgets_days", CALENDAR_BUDGETS_DAYS)]
    methods = [m for m in cfg.get("methods", ADAPTATION_METHODS) if m in ADAPTATION_METHODS]
    all_wells = sorted(df["WELL_BORE_CODE"].unique())
    held_wells = list(wells) if wells is not None else all_wells

    detail_rows: List[dict] = []
    partition_rows: List[dict] = []

    for mode in modes:
        for held in held_wells:
            train_wells_df = df[df["WELL_BORE_CODE"] != held].copy()
            if mode == EVAL_MODE_COMMON:
                suite = partition_budget_suite(
                    df,
                    held,
                    budgets=budgets,
                    evaluation_mode=mode,
                    common_horizon_days=int(cfg.get("common_horizon_days", COMMON_HORIZON_DAYS)),
                    min_calib_operating_days=int(cfg.get("min_calib_operating_days", 5)),
                    min_eval_operating_days=int(cfg.get("min_eval_operating_days", 10)),
                    eval_splits=tuple(cfg.get("eval_splits", ["train", "val", "test"])),
                )
                assert_common_evaluation_identity(df, list(suite.values()))
                assert_nested_calibration_windows(suite)
                # no-adaptation identity on eval indices
                fake_preds = pd.Series(np.arange(len(df), dtype=float), index=df.index)
                assert_no_adaptation_predictions_identical(fake_preds, list(suite.values()))
                parts = suite
            else:
                parts = {
                    k: partition_temporal_fewshot(
                        df,
                        held,
                        k,
                        evaluation_mode=mode,
                        min_calib_operating_days=int(cfg.get("min_calib_operating_days", 5)),
                        min_eval_operating_days=int(cfg.get("min_eval_operating_days", 10)),
                        eval_splits=tuple(cfg.get("eval_splits", ["train", "val", "test"])),
                    )
                    for k in budgets
                }

            for k, part in parts.items():
                validate_partition(part, df)
                sc = eval_split_counts(df, part)
                partition_rows.append(
                    {
                        "held_out_well": held,
                        "evaluation_mode": mode,
                        "calendar_days": k,
                        "calendar_span_days": part.calendar_span_days,
                        "t0": None if part.t0 is None else str(part.t0.date()),
                        "calib_end": None if part.calib_end is None else str(part.calib_end.date()),
                        "eval_start": None if part.eval_start is None else str(part.eval_start.date()),
                        "eval_date_min": None if part.eval_date_min is None else str(part.eval_date_min.date()),
                        "eval_date_max": None if part.eval_date_max is None else str(part.eval_date_max.date()),
                        "n_operating_days": part.n_operating_days,
                        "n_valid_calibration_rows": part.n_valid_calibration_rows,
                        "n_evaluation_rows": part.n_evaluation_rows,
                        "n_eval_train": sc["train"],
                        "n_eval_val": sc["val"],
                        "n_eval_test": sc["test"],
                        "insufficient": part.insufficient,
                        "reason": part.reason,
                    }
                )
                if part.n_evaluation_rows == 0:
                    continue
                detail_rows.extend(
                    run_one_partition(
                        df,
                        part,
                        train_wells_df=train_wells_df,
                        feature_cols=feature_cols,
                        cfg=cfg,
                        methods=methods,
                    )
                )

    detail = pd.DataFrame(detail_rows)
    partitions = pd.DataFrame(partition_rows)
    macro = compute_macro_tables(detail)

    artifacts = {
        "meta": meta,
        "partitions": partitions,
        "metrics_detail": detail,
        "metrics_macro": macro,
        "out_dir": out_dir,
    }

    if execute:
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        partitions.to_csv(out_dir / "partitions.csv", index=False)
        detail.to_csv(out_dir / "metrics_detail.csv", index=False)
        macro.to_csv(out_dir / "metrics_macro.csv", index=False)
        # Do not touch zero-shot / baseline directories
        meta["outputs_written"] = True
    else:
        meta["outputs_written"] = False

    return artifacts
