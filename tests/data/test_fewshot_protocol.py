"""Chronological separation and leakage-prevention tests for Task A1 few-shot protocol."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.fewshot_protocol import (
    COMMON_HORIZON_DAYS,
    DEFAULT_MIN_PER_WELL_TRAIN,
    DEFAULT_TRAIN_END,
    EVAL_MODE_COMMON,
    EVAL_MODE_OPERATIONAL,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    FewShotPartition,
    apply_bias_correction,
    apply_calibration_mean,
    apply_linear_calibration,
    assert_chronological_separation,
    assert_common_evaluation_identity,
    assert_disjoint_indices,
    assert_identical_eval_indices,
    assert_methods_share_eval_index,
    assert_nested_calibration_windows,
    assert_no_adaptation_predictions_identical,
    assert_no_eval_labels_in_calibration,
    assert_no_well_id_features,
    assert_split_column_not_a_feature,
    assert_test_not_used_for_selection,
    eligible_calibration_pool,
    eval_index_for_split,
    eval_split_counts,
    fit_bias_correction,
    fit_calibration_mean,
    fit_linear_calibration,
    macro_average_equal_weight,
    method_sample_status,
    partition_budget_suite,
    partition_temporal_fewshot,
    summarize_budgets,
    validate_partition,
)


def _synthetic_panel() -> pd.DataFrame:
    """
    Held-out well W5: operating from 2015-01-05 through late 2015.
    Train period ends 2015-03-31; val through 2015-08-31; then test.
    Includes shut-in gaps so calendar days != operating-day counts.
    """
    rows = []
    idx = 0
    for well in ["W1", "W2"]:
        for d in pd.date_range("2014-06-01", "2015-10-15", freq="D"):
            if d.day % 11 == 0:
                continue
            split = "train" if d <= DEFAULT_TRAIN_END else ("val" if d <= pd.Timestamp("2015-08-31") else "test")
            rows.append(
                {
                    "idx": idx,
                    "WELL_BORE_CODE": well,
                    "DATEPRD": d,
                    "is_operating": True,
                    "split": split,
                    "BORE_OIL_VOL": 100.0,
                }
            )
            idx += 1

    for d in pd.date_range("2015-01-05", "2015-10-15", freq="D"):
        if d == pd.Timestamp("2015-01-05"):
            operating = True
        else:
            operating = d.day % 5 != 0
        if not operating:
            continue
        split = "train" if d <= DEFAULT_TRAIN_END else ("val" if d <= pd.Timestamp("2015-08-31") else "test")
        rows.append(
            {
                "idx": idx,
                "WELL_BORE_CODE": "W5",
                "DATEPRD": d,
                "is_operating": True,
                "split": split,
                "BORE_OIL_VOL": 200.0 + (d - pd.Timestamp("2015-01-05")).days,
            }
        )
        idx += 1

    return pd.DataFrame(rows).set_index("idx")


def _clone_part(part: FewShotPartition, **overrides) -> FewShotPartition:
    fields = {
        "held_out_well": part.held_out_well,
        "calendar_budget_days": part.calendar_budget_days,
        "calendar_span_days": part.calendar_span_days,
        "evaluation_mode": part.evaluation_mode,
        "t0": part.t0,
        "calib_end": part.calib_end,
        "eval_start": part.eval_start,
        "eval_date_min": part.eval_date_min,
        "eval_date_max": part.eval_date_max,
        "n_operating_days": part.n_operating_days,
        "n_valid_calibration_rows": part.n_valid_calibration_rows,
        "n_evaluation_rows": part.n_evaluation_rows,
        "insufficient": part.insufficient,
        "reason": part.reason,
        "calib_index": part.calib_index,
        "valid_calib_index": part.valid_calib_index,
        "eval_index": part.eval_index,
    }
    fields.update(overrides)
    return FewShotPartition(**fields)


def test_eligible_pool_excludes_post_train_and_other_wells():
    df = _synthetic_panel()
    pool = eligible_calibration_pool(df, "W5")
    assert (pool["WELL_BORE_CODE"] == "W5").all()
    assert (pd.to_datetime(pool["DATEPRD"]) <= DEFAULT_TRAIN_END).all()
    assert (pool["is_operating"] == True).all()  # noqa: E712
    assert pool["DATEPRD"].min() == pd.Timestamp("2015-01-05")
    assert set(pool["split"].unique()) <= {"train"}


def test_partition_uses_earliest_prefix_not_random_throughout():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(
        df, "W5", calendar_budget_days=14, evaluation_mode=EVAL_MODE_OPERATIONAL
    )
    validate_partition(part, df)
    assert part.t0 == pd.Timestamp("2015-01-05")
    assert part.calib_end == pd.Timestamp("2015-01-18")
    assert part.calendar_budget_days == 14
    assert part.calendar_span_days == 14
    calib_dates = pd.to_datetime(df.loc[part.calib_index, "DATEPRD"])
    assert calib_dates.min() == part.t0
    assert calib_dates.max() <= part.calib_end
    assert (calib_dates >= part.t0).all()
    assert part.n_operating_days < 14
    assert part.n_operating_days == int(len(calib_dates))
    assert part.n_valid_calibration_rows == part.n_operating_days


def test_operational_eval_starts_immediately_after_each_calib_window():
    df = _synthetic_panel()
    p7 = partition_temporal_fewshot(df, "W5", 7, evaluation_mode=EVAL_MODE_OPERATIONAL)
    p30 = partition_temporal_fewshot(df, "W5", 30, evaluation_mode=EVAL_MODE_OPERATIONAL)
    validate_partition(p7, df)
    validate_partition(p30, df)
    assert p7.eval_start == p7.calib_end
    assert p30.eval_start == p30.calib_end
    assert p7.calib_end < p30.calib_end
    # Different evaluation periods by budget
    assert p7.eval_date_min is not None and p30.eval_date_min is not None
    assert p7.eval_date_min < p30.eval_date_min
    assert not p7.eval_index.equals(p30.eval_index)
    assert p7.n_evaluation_rows > p30.n_evaluation_rows
    # Exact ranges reported
    assert p7.eval_date_max is not None
    assert pd.to_datetime(df.loc[p7.eval_index, "DATEPRD"]).min() == p7.eval_date_min
    assert pd.to_datetime(df.loc[p7.eval_index, "DATEPRD"]).max() == p7.eval_date_max


def test_common_evaluation_window_identical_rows_after_30day_horizon():
    df = _synthetic_panel()
    suite = partition_budget_suite(
        df, "W5", budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON, common_horizon_days=30
    )
    for part in suite.values():
        validate_partition(part, df)
        assert part.evaluation_mode == EVAL_MODE_COMMON

    assert_identical_eval_indices(list(suite.values()))
    # Shared eval_start = 30-day horizon end from t0
    t0 = suite[7].t0
    horizon_end = t0 + pd.Timedelta(days=COMMON_HORIZON_DAYS - 1)
    for k in (7, 14, 30):
        assert suite[k].eval_start == horizon_end
        assert suite[k].eval_index.equals(suite[30].eval_index)
        assert suite[k].n_evaluation_rows == suite[30].n_evaluation_rows
        eval_dates = pd.to_datetime(df.loc[suite[k].eval_index, "DATEPRD"])
        assert (eval_dates > horizon_end).all()

    # Calibration still differs by budget
    assert suite[7].n_operating_days < suite[30].n_operating_days
    assert suite[7].calib_end < suite[30].calib_end
    # For K=30, eval_start equals calib_end
    assert suite[30].eval_start == suite[30].calib_end
    # Gap days after K=7 calib are not in K=7 calib and not in shared eval
    gap = df[
        (df.WELL_BORE_CODE == "W5")
        & (df.is_operating == True)  # noqa: E712
        & (pd.to_datetime(df.DATEPRD) > suite[7].calib_end)
        & (pd.to_datetime(df.DATEPRD) <= suite[7].eval_start)
    ]
    assert len(gap) > 0
    assert gap.index.intersection(suite[7].calib_index).empty
    assert gap.index.intersection(suite[7].eval_index).empty


def test_common_vs_operational_separate_budget_from_eval_period():
    df = _synthetic_panel()
    common = summarize_budgets(
        df, wells=["W5"], budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON
    )
    ops = summarize_budgets(
        df, wells=["W5"], budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_OPERATIONAL
    )
    # Common: identical n_evaluation_rows across budgets
    assert common["n_evaluation_rows"].nunique() == 1
    assert common["eval_start"].nunique() == 1
    # Operational: eval counts/starts differ
    assert ops["n_evaluation_rows"].nunique() > 1
    assert ops["eval_start"].nunique() > 1
    assert set(common["evaluation_mode"]) == {EVAL_MODE_COMMON}
    assert set(ops["evaluation_mode"]) == {EVAL_MODE_OPERATIONAL}
    for col in ("eval_date_min", "eval_date_max", "n_operating_days", "n_valid_calibration_rows"):
        assert col in ops.columns
        assert ops[col].notna().all()


def test_eval_strictly_after_eval_start_no_calib_labels():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W5", calendar_budget_days=7, evaluation_mode=EVAL_MODE_OPERATIONAL)
    validate_partition(part, df)
    eval_dates = pd.to_datetime(df.loc[part.eval_index, "DATEPRD"])
    assert (eval_dates > part.eval_start).all()
    assert (eval_dates > part.calib_end).all()
    # Post-calib train-period days are allowed in eval (not used for fitting)
    assert set(df.loc[part.eval_index, "split"].unique()) <= {"train", "val", "test"}
    assert part.calib_index.intersection(part.eval_index).empty


def test_chronological_separation_fails_on_swapped_indices():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W5", calendar_budget_days=14)
    leaked = _clone_part(
        part,
        n_operating_days=part.n_evaluation_rows,
        n_evaluation_rows=part.n_operating_days,
        insufficient=False,
        reason="injected_leak",
        calib_index=part.eval_index,
        eval_index=part.calib_index,
    )
    with pytest.raises(AssertionError, match="Chronology leak"):
        assert_chronological_separation(leaked, df)


def test_no_eval_labels_in_calibration():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W5", calendar_budget_days=30)
    validate_partition(part, df)
    val_idx = df[(df.WELL_BORE_CODE == "W5") & (df.split == "val")].index[:3]
    bad = _clone_part(
        part,
        n_operating_days=len(part.calib_index.union(val_idx)),
        insufficient=False,
        reason="injected_val_in_calib",
        calib_index=part.calib_index.union(val_idx),
    )
    with pytest.raises(AssertionError, match="non-train splits|after train_end"):
        assert_no_eval_labels_in_calibration(bad, df)


def test_disjoint_calib_eval_indices():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W5", calendar_budget_days=14)
    assert_disjoint_indices(part)
    overlap = _clone_part(
        part,
        insufficient=False,
        reason="overlap",
        eval_index=part.calib_index[:2].union(part.eval_index),
    )
    with pytest.raises(AssertionError, match="overlap"):
        assert_disjoint_indices(overlap)


def test_insufficient_flag_when_min_not_met():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(
        df,
        "W5",
        calendar_budget_days=7,
        min_calib_operating_days=10_000,
        min_eval_operating_days=1,
    )
    assert part.insufficient is True
    assert "n_operating_days" in part.reason


def test_empty_pool_well_marked_insufficient():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W_MISSING", calendar_budget_days=7)
    assert part.insufficient is True
    assert part.n_operating_days == 0
    assert part.n_evaluation_rows == 0
    validate_partition(part, df)


def test_calib_capped_at_train_end_operational():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(
        df, "W5", calendar_budget_days=500, evaluation_mode=EVAL_MODE_OPERATIONAL
    )
    assert part.calib_end == DEFAULT_TRAIN_END
    assert part.calendar_span_days == int((part.calib_end - part.t0).days) + 1
    assert part.calendar_span_days < 500
    validate_partition(part, df)
    calib_dates = pd.to_datetime(df.loc[part.calib_index, "DATEPRD"])
    assert calib_dates.max() <= DEFAULT_TRAIN_END


def test_common_mode_rejects_budget_above_horizon():
    df = _synthetic_panel()
    with pytest.raises(ValueError, match="exceeds common_horizon"):
        partition_temporal_fewshot(
            df, "W5", calendar_budget_days=60, evaluation_mode=EVAL_MODE_COMMON, common_horizon_days=30
        )


def test_budgets_report_calendar_operating_valid_eval_counts():
    df = _synthetic_panel()
    table = summarize_budgets(
        df, wells=["W5"], budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_OPERATIONAL
    )
    assert list(table["calendar_days"]) == [7, 14, 30]
    for col in (
        "calendar_days",
        "calendar_span_days",
        "n_operating_days",
        "n_valid_calibration_rows",
        "n_evaluation_rows",
        "eval_start",
        "eval_date_min",
        "eval_date_max",
        "evaluation_mode",
    ):
        assert col in table.columns
    assert (table["n_operating_days"] > 0).all()
    assert (table["n_valid_calibration_rows"] <= table["n_operating_days"]).all()
    assert (table["n_evaluation_rows"] > 0).all()
    assert table.loc[table.calendar_days == 30, "n_operating_days"].iloc[0] >= table.loc[
        table.calendar_days == 7, "n_operating_days"
    ].iloc[0]


def test_valid_calibration_rows_exclude_nonfinite_targets():
    df = _synthetic_panel()
    part = partition_temporal_fewshot(df, "W5", calendar_budget_days=14)
    dirty = df.copy()
    dirty.loc[part.calib_index[0], "BORE_OIL_VOL"] = np.nan
    part2 = partition_temporal_fewshot(dirty, "W5", calendar_budget_days=14)
    assert part2.n_valid_calibration_rows == part2.n_operating_days - 1
    assert part.calib_index[0] not in part2.valid_calib_index


def test_well_id_features_forbidden():
    assert_no_well_id_features(["AVG_WHP_P", "orifice_proxy"])
    with pytest.raises(AssertionError, match="Well-ID"):
        assert_no_well_id_features(["AVG_WHP_P", "WELL_BORE_CODE"])
    with pytest.raises(AssertionError, match="Well-ID"):
        assert_no_well_id_features(["well_W1"])


def test_calibration_mean_baseline_formula():
    y_calib = np.array([10.0, 20.0, 30.0])
    params = fit_calibration_mean(y_calib)
    assert params["ok"] is True
    assert params["mu"] == pytest.approx(20.0)
    assert params["n"] == 3
    pred = apply_calibration_mean(5, params)
    assert pred.shape == (5,)
    assert pred == pytest.approx(np.full(5, 20.0))
    params2 = fit_calibration_mean(np.array([10.0, np.nan, 30.0]))
    assert params2["mu"] == pytest.approx(20.0)
    assert params2["n"] == 2


def test_calibration_mean_insufficient_empty():
    params = fit_calibration_mean(np.array([np.nan, np.nan]))
    assert params["ok"] is False


def test_bias_correction_exact_formula():
    y = np.array([10.0, 12.0, 14.0, 16.0])
    pred = np.array([8.0, 10.0, 12.0, 14.0])
    b_expected = float(np.mean(y - pred))
    bparams = fit_bias_correction(y, pred)
    assert bparams["ok"] is True
    assert bparams["b"] == pytest.approx(b_expected)
    assert bparams["b"] == pytest.approx(2.0)
    assert apply_bias_correction(pred, bparams) == pytest.approx(y)
    b2 = fit_bias_correction(y[:3], pred[:3])
    assert b2["n"] == 3
    assert b2["b"] == pytest.approx(float(np.mean(y[:3] - pred[:3])))


def test_linear_calibration_exact_ols_formula():
    pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.0 * pred + 1.0
    varx = float(np.var(pred))
    a_expected = float(np.cov(pred, y, ddof=0)[0, 1] / varx)
    b_expected = float(np.mean(y) - a_expected * np.mean(pred))
    lparams = fit_linear_calibration(y, pred)
    assert lparams["ok"] is True
    assert lparams["a"] == pytest.approx(a_expected)
    assert lparams["b"] == pytest.approx(b_expected)
    assert lparams["a"] == pytest.approx(2.0)
    assert lparams["b"] == pytest.approx(1.0)
    assert apply_linear_calibration(pred, lparams) == pytest.approx(y)


def test_linear_calibration_zero_variance_unavailable():
    pred = np.array([5.0, 5.0, 5.0, 5.0])
    y = np.array([7.0, 9.0, 8.0, 10.0])
    params = fit_linear_calibration(y, pred)
    assert params["ok"] is False
    assert params["reason"] == "zero_variance_yhat_calib"
    assert method_sample_status("linear_calibration", n_valid_calibration_rows=4, n_evaluation_rows=50) == STATUS_OK


def test_linear_calibration_rejects_too_few_points():
    params = fit_linear_calibration(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert params["ok"] is False
    assert method_sample_status("linear_calibration", n_valid_calibration_rows=2, n_evaluation_rows=50) == STATUS_INSUFFICIENT


def test_bias_correction_rejects_too_few_points():
    params = fit_bias_correction(np.array([1.0]), np.array([0.5]))
    assert params["ok"] is False
    assert method_sample_status("bias_correction", n_valid_calibration_rows=1, n_evaluation_rows=50) == STATUS_INSUFFICIENT


def test_per_well_min_sample_frozen_at_30_insufficient_data():
    assert DEFAULT_MIN_PER_WELL_TRAIN == 30
    assert (
        method_sample_status("per_well_xgb", n_valid_calibration_rows=29, n_evaluation_rows=100)
        == STATUS_INSUFFICIENT
    )
    assert (
        method_sample_status("per_well_xgb", n_valid_calibration_rows=30, n_evaluation_rows=100)
        == STATUS_OK
    )
    df = _synthetic_panel()
    table = summarize_budgets(df, wells=["W5"], budgets=(7,), evaluation_mode=EVAL_MODE_COMMON)
    assert table.iloc[0]["n_valid_calibration_rows"] < DEFAULT_MIN_PER_WELL_TRAIN
    assert table.iloc[0]["per_well_xgb_status"] == STATUS_INSUFFICIENT


def test_calibration_mean_status_gate():
    assert method_sample_status("calibration_mean", 0, 10) == STATUS_INSUFFICIENT
    assert method_sample_status("calibration_mean", 1, 10) == STATUS_OK


def test_partition_requires_split_column():
    df = _synthetic_panel().drop(columns=["split"])
    with pytest.raises(ValueError, match="split"):
        partition_temporal_fewshot(df, "W5", calendar_budget_days=7)


def test_common_evaluation_identity_ids_dates_counts_timestamps():
    df = _synthetic_panel()
    suite = partition_budget_suite(df, "W5", budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
    assert_common_evaluation_identity(df, list(suite.values()))


def test_nested_calibration_windows_each_k_own_prefix():
    df = _synthetic_panel()
    suite = partition_budget_suite(df, "W5", budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
    assert_nested_calibration_windows(suite)
    # Each K uses only its own window: max calib date == calib_end bound respected
    for k, p in suite.items():
        d = pd.to_datetime(df.loc[p.calib_index, "DATEPRD"])
        assert d.max() <= p.calib_end
        assert d.min() == p.t0


def test_no_adaptation_predictions_identical_across_common_budgets():
    df = _synthetic_panel()
    suite = partition_budget_suite(df, "W5", budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
    # Deterministic fake global predictions indexed by row id
    preds = pd.Series(np.arange(len(df), dtype=float) + 0.5, index=df.index)
    assert_no_adaptation_predictions_identical(preds, list(suite.values()))


def test_split_and_well_id_not_model_features():
    from src.features.physical_a1 import a1_feature_sets

    feats = a1_feature_sets()["A1_physical_compact"]
    assert_split_column_not_a_feature(feats)
    with pytest.raises(AssertionError, match="Split/well"):
        assert_split_column_not_a_feature(list(feats) + ["split"])


def test_calibration_formulas_ignore_eval_targets():
    """Baseline fairness: fit params must not change when eval y is mutated."""
    y_calib = np.array([10.0, 20.0, 30.0, 40.0])
    yhat_calib = np.array([9.0, 18.0, 27.0, 36.0])
    y_eval_a = np.array([100.0, 200.0])
    y_eval_b = np.array([-1.0, -2.0])
    # calibration_mean
    mu = fit_calibration_mean(y_calib)["mu"]
    assert apply_calibration_mean(len(y_eval_a), {"mu": mu})[0] == pytest.approx(mu)
    assert apply_calibration_mean(len(y_eval_b), {"mu": mu})[0] == pytest.approx(mu)
    # bias / linear fitted only on calib; mutating eval y cannot enter fit
    b = fit_bias_correction(y_calib, yhat_calib)
    lin = fit_linear_calibration(y_calib, yhat_calib)
    assert b["b"] == pytest.approx(float(np.mean(y_calib - yhat_calib)))
    # Re-fit with same calib after "seeing" different eval — identical params
    assert fit_bias_correction(y_calib, yhat_calib) == b
    assert fit_linear_calibration(y_calib, yhat_calib)["a"] == pytest.approx(lin["a"])
    assert fit_linear_calibration(y_calib, yhat_calib)["b"] == pytest.approx(lin["b"])
    # Sanity: eval targets are not arguments to fit_* at all
    assert y_eval_a is not None and y_eval_b is not None


def test_real_panel_common_identity_and_operational_ranges_if_present():
    """Optional integration audit against locked processed panel (skip if missing)."""
    path = ROOT / "data" / "processed" / "daily_with_split.csv"
    if not path.exists():
        pytest.skip("daily_with_split.csv not present")
    df = pd.read_csv(path, parse_dates=["DATEPRD"])
    wells = sorted(df["WELL_BORE_CODE"].unique())
    for w in wells:
        suite = partition_budget_suite(df, w, budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
        for p in suite.values():
            validate_partition(p, df)
        assert_common_evaluation_identity(df, list(suite.values()))
        assert_nested_calibration_windows(suite)
        preds = pd.Series(np.arange(len(df), dtype=float), index=df.index)
        assert_no_adaptation_predictions_identical(preds, list(suite.values()))

        ops = {
            k: partition_temporal_fewshot(df, w, k, evaluation_mode=EVAL_MODE_OPERATIONAL)
            for k in (7, 14, 30)
        }
        for p in ops.values():
            validate_partition(p, df)
        assert ops[7].eval_start < ops[14].eval_start < ops[30].eval_start
        assert ops[7].n_evaluation_rows > ops[30].n_evaluation_rows
        assert ops[30].eval_index.isin(ops[7].eval_index).all()


def test_config_points_to_split_aware_input():
    import yaml

    cfg_path = ROOT / "configs" / "task_a1_fewshot.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    data_path = ROOT / cfg["processed_data"]
    if not data_path.exists():
        pytest.skip("processed panel not present")
    df = pd.read_csv(data_path, nrows=5)
    assert "split" in df.columns
    assert cfg["select_method_on"] == "val_subset_of_eval"
    assert_test_not_used_for_selection(cfg["select_method_on"])
    assert cfg["reporting"]["primary_development_split"] == "val"
    assert cfg["reporting"]["final_evaluation_split"] == "test"
    assert cfg["reporting"]["pooled_metrics"] == "supplementary_only"


def test_split_aware_panel_matches_processed_targets_and_locked_cutoffs():
    proc = ROOT / "data" / "processed" / "daily_processed.csv"
    splitp = ROOT / "data" / "processed" / "daily_with_split.csv"
    if not proc.exists() or not splitp.exists():
        pytest.skip("processed panels not present")
    df_p = pd.read_csv(proc, parse_dates=["DATEPRD"])
    df_s = pd.read_csv(splitp, parse_dates=["DATEPRD"])
    assert len(df_p) == len(df_s)
    assert (df_p["WELL_BORE_CODE"].astype(str).values == df_s["WELL_BORE_CODE"].astype(str).values).all()
    assert (pd.to_datetime(df_p["DATEPRD"]).values == pd.to_datetime(df_s["DATEPRD"]).values).all()
    y_p = pd.to_numeric(df_p["BORE_OIL_VOL"], errors="coerce")
    y_s = pd.to_numeric(df_s["BORE_OIL_VOL"], errors="coerce")
    assert np.isclose(y_p, y_s, equal_nan=True).all()
    assert not df_s.duplicated(["WELL_BORE_CODE", "DATEPRD"]).any()
    # Locked C_73_9_18
    expected = np.where(
        df_s["DATEPRD"] <= DEFAULT_TRAIN_END,
        "train",
        np.where(df_s["DATEPRD"] <= pd.Timestamp("2015-08-31"), "val", "test"),
    )
    assert (df_s["split"].astype(str).values == expected).all()
    # Extra lag column must not be an A1 feature
    from src.features.physical_a1 import a1_feature_sets

    assert "rate_per_hour_lag1" not in a1_feature_sets()["A1_physical_compact"]
    assert_split_column_not_a_feature(a1_feature_sets()["A1_physical_compact"])


def test_split_specific_reporting_counts_and_method_shared_eval():
    df = _synthetic_panel()
    suite = partition_budget_suite(df, "W5", budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
    for p in suite.values():
        sc = eval_split_counts(df, p)
        assert sc["train"] + sc["val"] + sc["test"] == p.n_evaluation_rows
        assert len(eval_index_for_split(df, p, "val")) == sc["val"]
        assert len(eval_index_for_split(df, p, "test")) == sc["test"]
        # Methods within K must share eval index (simulate three methods)
        assert_methods_share_eval_index([p.eval_index, p.eval_index.copy(), p.eval_index])
    # Split counts identical across K under common mode
    assert eval_split_counts(df, suite[7]) == eval_split_counts(df, suite[30])
    table = summarize_budgets(df, wells=["W5"], budgets=(7, 14, 30), evaluation_mode=EVAL_MODE_COMMON)
    assert {"n_eval_train", "n_eval_val", "n_eval_test"}.issubset(table.columns)
    assert table["n_eval_val"].nunique() == 1


def test_test_labels_never_used_for_selection_policy():
    assert_test_not_used_for_selection("val_subset_of_eval")
    with pytest.raises(AssertionError, match="validation only"):
        assert_test_not_used_for_selection("test")
    with pytest.raises(AssertionError, match="validation only"):
        assert_test_not_used_for_selection("test_subset_of_eval")


def test_macro_average_equal_weight_not_sample_weighted():
    # Large well 100 vs small well 0 → equal-weight mean is 50, not ~100
    assert macro_average_equal_weight([0.0, 100.0]) == pytest.approx(50.0)
