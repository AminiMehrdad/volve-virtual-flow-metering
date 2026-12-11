"""Runner-level tests for Task A1 few-shot experiment (synthetic fixtures only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.baselines import XGBRegressor
from src.train.fewshot_protocol import (
    EVAL_MODE_COMMON,
    EVAL_MODE_OPERATIONAL,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    fit_linear_calibration,
)
from src.train.fewshot_runner import (
    FORBIDDEN_FEATURE_NAMES,
    apply_adaptation_method,
    assert_feature_set_allowed,
    assert_no_eval_targets_in_fit,
    assert_no_test_labels_in_adaptation,
    compute_macro_tables,
    load_fewshot_config,
    metric_bundle,
    run_fewshot_experiment,
)


def _cfg_minimal() -> dict:
    return {
        "status": "protocol_only_do_not_execute",
        "processed_data": "data/processed/daily_with_split.csv",
        "outputs_dir": "outputs/diagnostics/task_a1_fewshot_test",
        "seed": 42,
        "train_end": "2015-03-31",
        "val_end": "2015-08-31",
        "feature_set": "A1_physical_compact",
        "scaler": "none",
        "artifact_policy": "keep_zeros",
        "xgb_params": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1},
        "calendar_budgets_days": [7, 14, 30],
        "common_horizon_days": 30,
        "min_calib_operating_days": 3,
        "min_eval_operating_days": 5,
        "min_calib_mean": 1,
        "min_bias_correction": 2,
        "min_linear_calibration": 3,
        "min_per_well_train": 30,
        "eval_splits": ["train", "val", "test"],
        "evaluation_modes": [EVAL_MODE_COMMON, EVAL_MODE_OPERATIONAL],
        "methods": [
            "zero_shot_global_xgb",
            "calibration_mean",
            "bias_correction",
            "linear_calibration",
            "per_well_xgb",
            "train_mean_reference",
        ],
        "select_method_on": "val_subset_of_eval",
        "reporting": {
            "primary_development_split": "val",
            "final_evaluation_split": "test",
            "pooled_metrics": "supplementary_only",
            "macro_average": "equal_weight_per_well",
        },
    }


def _synthetic_fixture() -> pd.DataFrame:
    """Two train wells + one held-out well with enough history for K=7/14/30."""
    rows = []
    idx = 0
    rng = np.random.default_rng(0)
    train_end = pd.Timestamp("2015-03-31")
    val_end = pd.Timestamp("2015-08-31")

    def sensors(rate_scale: float, i: int):
        choke = 40 + 10 * np.sin(i / 7)
        whp = 50 + 5 * np.cos(i / 5)
        return {
            "ON_STREAM_HRS": 24.0,
            "AVG_WHP_P": float(whp),
            "AVG_WHT_P": 70.0,
            "AVG_CHOKE_SIZE_P": float(choke),
            "DP_CHOKE_SIZE": float(max(5.0, whp * 0.3)),
            "AVG_DOWNHOLE_PRESSURE": 150.0 + rate_scale,
            "AVG_DOWNHOLE_TEMPERATURE": 90.0,
            "AVG_DP_TUBING": 80.0,
            "BORE_OIL_VOL": float(rate_scale * (10 + 0.2 * choke) + rng.normal(0, 1)),
            "is_operating": True,
            "rate_per_hour_lag1": 999.0,  # forbidden if used as feature
        }

    for well, scale in [("TW1", 20.0), ("TW2", 25.0)]:
        for i, d in enumerate(pd.date_range("2014-01-01", "2015-10-15", freq="D")):
            if d.day % 9 == 0:
                continue
            split = "train" if d <= train_end else ("val" if d <= val_end else "test")
            rows.append({"idx": idx, "WELL_BORE_CODE": well, "DATEPRD": d, "split": split, **sensors(scale, i)})
            idx += 1

    # Held-out well: starts 2015-01-05
    for i, d in enumerate(pd.date_range("2015-01-05", "2015-10-15", freq="D")):
        if d != pd.Timestamp("2015-01-05") and d.day % 5 == 0:
            continue
        split = "train" if d <= train_end else ("val" if d <= val_end else "test")
        rows.append({"idx": idx, "WELL_BORE_CODE": "HW", "DATEPRD": d, "split": split, **sensors(40.0, i)})
        idx += 1

    return pd.DataFrame(rows).set_index("idx")


@pytest.mark.skipif(XGBRegressor is None, reason="xgboost unavailable")
def test_runner_fixture_end_to_end_no_production_write(tmp_path):
    cfg = _cfg_minimal()
    cfg["outputs_dir"] = str(tmp_path / "out")
    df = _synthetic_fixture()
    result = run_fewshot_experiment(cfg, execute=False, df=df, wells=["HW"], out_root=tmp_path / "out")
    assert result["meta"]["mode"] == "fixture_test"
    assert result["meta"]["outputs_written"] is False
    assert not result["out_dir"].exists()
    assert "run_id" in result["meta"]
    assert "config_hash" in result["meta"]
    assert "input_file_hash" in result["meta"]
    assert result["meta"]["protocol_version"]
    detail = result["metrics_detail"]
    assert not detail.empty
    # common identity reflected in equal n_evaluation_rows across K for HW common mode
    common = result["partitions"]
    c = common[(common.evaluation_mode == EVAL_MODE_COMMON) & (common.held_out_well == "HW")]
    assert c["n_evaluation_rows"].nunique() == 1
    assert set(c["n_eval_val"])  # column present
    # methods with successful preds share the same eval n within K/mode/val
    sub = detail[
        (detail.evaluation_mode == EVAL_MODE_COMMON)
        & (detail.split_slice == "val")
        & (detail.status == STATUS_OK)
    ]
    for k, g in sub.groupby("calendar_days"):
        assert g["n"].nunique() == 1
        assert (g["n"] > 0).all()


def test_refuses_production_without_execute():
    cfg = _cfg_minimal()
    with pytest.raises(RuntimeError, match="execute=True"):
        run_fewshot_experiment(cfg, execute=False, df=None)


def test_no_evaluation_labels_in_fitting_assertion():
    fit_idx = pd.Index([1, 2, 3])
    eval_idx = pd.Index([3, 4, 5])
    with pytest.raises(AssertionError, match="evaluation rows entered"):
        assert_no_eval_targets_in_fit(fit_idx, eval_idx, "unit")
    assert_no_eval_targets_in_fit(pd.Index([1, 2]), eval_idx, "unit")


def test_no_test_labels_in_adaptation():
    df = pd.DataFrame({"split": ["train", "train", "test"]}, index=[10, 11, 12])
    assert_no_test_labels_in_adaptation(df, pd.Index([10, 11]), "ok")
    with pytest.raises(AssertionError, match="test labels"):
        assert_no_test_labels_in_adaptation(df, pd.Index([11, 12]), "bad")


def test_forbidden_features_including_rate_lag():
    with pytest.raises(AssertionError):
        assert_feature_set_allowed(["AVG_WHP_P", "rate_per_hour_lag1"])
    with pytest.raises(AssertionError):
        assert_feature_set_allowed(["AVG_WHP_P", "split"])
    assert "rate_per_hour_lag1" in FORBIDDEN_FEATURE_NAMES
    assert_feature_set_allowed(["AVG_WHP_P", "orifice_proxy", "ON_STREAM_HRS"])


def test_ols_zero_variance_insufficient_not_silent_substitute():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yhat = np.array([5.0, 5.0, 5.0, 5.0])
    params = fit_linear_calibration(y, yhat)
    assert params["ok"] is False
    assert params["reason"] == "zero_variance_yhat_calib"
    pred, status, out = apply_adaptation_method(
        "linear_calibration",
        y_calib=y,
        yhat_calib=yhat,
        yhat_eval=np.array([5.0, 5.0]),
        n_eval=2,
        per_well_pred=None,
        train_mean=0.0,
        n_valid_calib=4,
        n_eval_rows=2,
    )
    assert status == STATUS_INSUFFICIENT
    assert np.isnan(pred).all()


def test_bias_and_calib_mean_formulas_via_adapter():
    y = np.array([10.0, 12.0, 14.0])
    yhat = np.array([8.0, 10.0, 12.0])
    pred, status, params = apply_adaptation_method(
        "bias_correction",
        y_calib=y,
        yhat_calib=yhat,
        yhat_eval=np.array([8.0, 10.0]),
        n_eval=2,
        per_well_pred=None,
        train_mean=0.0,
        n_valid_calib=3,
        n_eval_rows=2,
    )
    assert status == STATUS_OK
    assert params["b"] == pytest.approx(2.0)
    assert pred == pytest.approx(np.array([10.0, 12.0]))

    pred2, status2, p2 = apply_adaptation_method(
        "calibration_mean",
        y_calib=y,
        yhat_calib=yhat,
        yhat_eval=np.array([0.0, 0.0]),
        n_eval=2,
        per_well_pred=None,
        train_mean=0.0,
        n_valid_calib=3,
        n_eval_rows=2,
    )
    assert status2 == STATUS_OK
    assert pred2 == pytest.approx(np.full(2, np.mean(y)))


def test_per_well_insufficient_below_30():
    pred, status, _ = apply_adaptation_method(
        "per_well_xgb",
        y_calib=np.arange(10.0),
        yhat_calib=np.arange(10.0),
        yhat_eval=np.zeros(5),
        n_eval=5,
        per_well_pred=None,
        train_mean=1.0,
        n_valid_calib=10,
        n_eval_rows=5,
        min_per_well_train=30,
    )
    assert status == STATUS_INSUFFICIENT
    assert np.isnan(pred).all()


def test_equal_weight_macro_average():
    detail = pd.DataFrame(
        [
            {
                "evaluation_mode": EVAL_MODE_COMMON,
                "calendar_days": 7,
                "method": "bias_correction",
                "split_slice": "val",
                "status": STATUS_OK,
                "held_out_well": "A",
                "R2": 0.0,
                "MAE": 1.0,
                "RMSE": 1.0,
                "WAPE": 0.1,
                "MASE": 1.0,
                "signed_bias": 0.0,
                "n": 10,
            },
            {
                "evaluation_mode": EVAL_MODE_COMMON,
                "calendar_days": 7,
                "method": "bias_correction",
                "split_slice": "val",
                "status": STATUS_OK,
                "held_out_well": "B",
                "R2": 1.0,
                "MAE": 100.0,
                "RMSE": 100.0,
                "WAPE": 0.9,
                "MASE": 2.0,
                "signed_bias": 1.0,
                "n": 1000,
            },
        ]
    )
    macro = compute_macro_tables(detail)
    row = macro.iloc[0]
    assert row["R2_macro"] == pytest.approx(0.5)
    assert row["MAE_macro"] == pytest.approx(50.5)
    assert row["macro_weighting"] == "equal_weight_per_well"


def test_config_load_and_test_isolation_policy():
    cfg = load_fewshot_config("configs/task_a1_fewshot.yaml")
    assert cfg["processed_data"].endswith("daily_with_split.csv")
    assert cfg["min_per_well_train"] == 30
    assert cfg["select_method_on"] == "val_subset_of_eval"


def test_metric_bundle_signed_bias():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([2.0, 3.0, 4.0])
    ref = np.array([1.5, 1.5, 1.5])
    m = metric_bundle(y, pred, ref)
    assert m["signed_bias"] == pytest.approx(1.0)
    assert m["n"] == 3


@pytest.mark.skipif(XGBRegressor is None, reason="xgboost unavailable")
def test_operational_ranges_differ_in_runner_partitions(tmp_path):
    cfg = _cfg_minimal()
    df = _synthetic_fixture()
    result = run_fewshot_experiment(cfg, execute=False, df=df, wells=["HW"], out_root=tmp_path / "out2")
    ops = result["partitions"][result["partitions"].evaluation_mode == EVAL_MODE_OPERATIONAL]
    starts = ops.set_index("calendar_days")["eval_start"]
    assert starts.loc[7] < starts.loc[14] < starts.loc[30]


def test_cli_refuses_without_execute():
    import importlib.util

    path = ROOT / "scripts" / "experiment_task_a1_fewshot.py"
    spec = importlib.util.spec_from_file_location("experiment_task_a1_fewshot", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    rc = mod.main([])
    assert rc == 2
