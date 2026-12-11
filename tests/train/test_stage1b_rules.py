"""Rules for Stage 1b. These tests do not fit a network and do not read Test."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.gap_impute import causal_imputed_window, classify_missing_date
from src.data.model_images import ModelTensors
from src.features.physical_a1 import A1_BASE_SENSORS
from src.train.decision_gate import evaluate_gate
from src.train.metric_policy import (
    block_bootstrap_mean_ci,
    choose_lowest,
    debiased_r2,
    error_metrics,
    format_skill,
    nmae,
    split_error_row,
    wape,
)
from src.train.stage1b import chronological_masks, fold_slices, window_matrix


def test_skill_below_minus_ten_is_censored():
    assert format_skill(-10.01) == "<-10"
    assert format_skill(-9.5) == "-9.500"
    assert format_skill(float("nan")) == ""


def test_error_metrics_match_mae_mse_rmse_and_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.5, 1.5, 3.5, 4.5])
    scored = error_metrics(y, pred)
    assert scored["n"] == 4
    assert scored["MAE"] == pytest.approx(np.mean(np.abs(pred - y)))
    assert scored["MSE"] == pytest.approx(np.mean((pred - y) ** 2))
    assert scored["RMSE"] == pytest.approx(np.sqrt(scored["MSE"]))
    assert scored["R2"] == pytest.approx(1.0 - scored["MSE"] / np.var(y))
    row = split_error_row("stage1b", "t0_core", "cnn", "val", y, pred)
    assert row["split"] == "validation"
    assert row["R2"] == pytest.approx(scored["R2"])


def test_wape_matches_nmae_on_positive_oil():
    y = np.array([10.0, 20.0, 30.0])
    pred = np.array([12.0, 18.0, 36.0])
    assert abs(wape(y, pred) - nmae(y, pred)) < 1e-12


def test_reference_choice_uses_only_fold_scores():
    scores = {
        "A1_ridge": [0.40, 0.40, 0.40, 0.40],
        "A1_window_xgboost": [0.20, 0.20, 0.20, 0.20],
        "A1_linear": [0.20, 0.20, 0.20, 0.20],
    }
    winner, value = choose_lowest(
        scores,
        ["A1_ridge", "A1_linear", "A1_window_ridge", "A1_xgboost", "A1_window_xgboost"],
    )
    assert winner == "A1_linear"
    assert abs(value - 0.20) < 1e-12


def test_holdout_is_the_last_tenth_of_dates():
    dates = pd.date_range("2010-01-01", periods=100, freq="D")
    fit, hold, info = chronological_masks(dates, 0.10)
    assert int(fit.sum()) == 90
    assert int(hold.sum()) == 10
    assert pd.Timestamp(dates[fit].max()) < pd.Timestamp(dates[hold].min())
    assert info["hold_date_min"] == "2010-04-01"
    assert not np.any(fit & hold)


def test_expanding_folds_do_not_look_forward():
    dates = pd.date_range("2008-01-01", periods=400, freq="D")
    for fold in fold_slices(dates, n_folds=4, first_cut_fraction=0.40):
        assert fold["pred_date_min"] > fold["train_date_max"]
        assert not np.any(fold["train_mask"] & fold["pred_mask"])


def test_debias_removes_a_constant():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = y + 5.0
    rows = debiased_r2(y, pred, np.array(["W", "W", "W", "W"]))
    assert abs(rows[0]["bias"] - 5.0) < 1e-12
    assert abs(rows[0]["R2_after_removing_bias"] - 1.0) < 1e-12


def test_bootstrap_blocks_stay_inside_one_well():
    wells = np.array(["A"] * 20 + ["B"] * 20)
    dates = np.tile(pd.date_range("2014-01-01", periods=20, freq="D"), 2)
    values = np.concatenate([np.zeros(20), np.full(20, 10.0)])
    out = block_bootstrap_mean_ci(values, wells, dates, block_length=5, n_resamples=50, seed=0)
    assert 0.0 < out["point"] < 10.0
    assert out["ci_low"] <= out["point"] <= out["ci_high"]


def test_gate_requires_a_gain_not_merely_a_nonzero_interval():
    win = evaluate_gate(0.10, 0.20, wells_won=3, ci_low=-0.4, ci_high=-0.1)
    assert win["proceed_to_pso"] is True
    worse = evaluate_gate(0.30, 0.20, wells_won=4, ci_low=0.1, ci_high=0.4)
    assert worse["proceed_to_pso"] is False
    cross = evaluate_gate(0.10, 0.20, wells_won=3, ci_low=-0.2, ci_high=0.05)
    assert cross["proceed_to_pso"] is False
    short = evaluate_gate(0.10, 0.20, wells_won=2, ci_low=-0.3, ci_high=-0.1)
    assert short["proceed_to_pso"] is False


def test_missing_date_causes():
    day = pd.Timestamp("2014-01-03")
    key = ("W", day)
    assert classify_missing_date("W", day, set(), {}, set()) == "absent_in_raw"
    assert (
        classify_missing_date("W", day, {key}, {key: "trim_pre_or_end_of_life"}, set())
        == "removed_by_cleaning:trim_pre_or_end_of_life"
    )
    assert classify_missing_date("W", day, {key}, {}, {key}) == "removed_missing_sensor_values"


def test_imputed_gap_uses_the_previous_day_and_ignores_the_future():
    rows = []
    for day, value in (("2014-01-01", 1.0), ("2014-01-02", 2.0), ("2014-01-04", 4.0), ("2014-01-05", 99.0)):
        row = {"DATEPRD": pd.Timestamp(day), "WELL_BORE_CODE": "W", "is_shutin": False, "is_partial": False}
        for sensor in A1_BASE_SENSORS:
            row[sensor] = value
        rows.append(row)
    frame = pd.DataFrame(rows)
    medians = {sensor: 0.0 for sensor in A1_BASE_SENSORS}
    sensors, _, _, missing = causal_imputed_window(frame, "2014-01-04", medians, seq_len=4)
    assert missing.tolist() == [0.0, 0.0, 1.0, 0.0]
    assert abs(sensors[2, 0] - 2.0) < 1e-12
    assert abs(sensors[3, 0] - 4.0) < 1e-12
    frame.loc[frame["DATEPRD"] == pd.Timestamp("2014-01-05"), A1_BASE_SENSORS] = 500.0
    again, _, _, _ = causal_imputed_window(frame, "2014-01-04", medians, seq_len=4)
    assert np.allclose(sensors, again)


def test_window_matrix_is_ten_days_of_sensors_and_masks():
    n, t, f = 2, 10, 8
    batch = ModelTensors(
        arm="t0_core",
        split="train",
        target_mode="oil",
        cnn_images=np.zeros((n, 1, 3, 3)),
        sequence_images=np.zeros((n, t, 1, 3, 3)),
        sequence_vectors=np.ones((n, t, f)),
        tabular=np.ones((n, f)),
        context_flags=np.zeros((n, t, 2)),
        y=np.ones(n),
        y_oil=np.ones(n),
        y_persist=np.ones(n),
        wells=np.array(["W", "W"]),
        dates=np.array(["2014-01-01", "2014-01-02"], dtype="datetime64[ns]"),
        window_has_shutin=np.zeros(n, dtype=bool),
        feature_columns=list(A1_BASE_SENSORS),
        side=3,
        seq_len=10,
    )
    matrix = window_matrix(batch)
    assert matrix.shape == (2, 100)


def test_decision_gate_document_is_the_written_rule():
    text = Path("docs/DECISION_GATE.md").read_text()
    assert "Do not edit this file after those runs start." in text
    assert "lowest score" in text
    assert "entirely below zero" in text
    assert "Test" in text
