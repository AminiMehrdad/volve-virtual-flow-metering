"""Unit tests for A1 temporal sensitivity diagnostic helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.diagnostics.a1_temporal_sensitivity import (
    assign_gap_group,
    assign_span_group,
    drop_feature_channel,
    hours_only_last_day,
    metrics_records,
    window_temporal_stats,
)


def test_window_stats_contiguous():
    dates = pd.date_range("2015-01-01", periods=10, freq="D")
    s = window_temporal_stats(dates)
    assert s["calendar_span_days"] == 9
    assert s["max_gap_days"] == 1
    assert s["n_gaps_gt_1"] == 0


def test_window_stats_with_gap():
    dates = [
        pd.Timestamp("2015-01-01"),
        pd.Timestamp("2015-01-02"),
        pd.Timestamp("2015-01-10"),
    ]
    s = window_temporal_stats(dates)
    assert s["calendar_span_days"] == 9
    assert s["max_gap_days"] == 8
    assert s["n_gaps_gt_1"] == 1


def test_predeclared_groups():
    gap_rules = {"mild_max_gap_days": 3}
    span_rules = {"short_max_span_days": 9, "medium_max_span_days": 14}
    assert assign_gap_group(1, gap_rules) == "contiguous"
    assert assign_gap_group(3, gap_rules) == "mild_gaps"
    assert assign_gap_group(4, gap_rules) == "large_gaps"
    assert assign_span_group(9, span_rules) == "short_span"
    assert assign_span_group(12, span_rules) == "medium_span"
    assert assign_span_group(15, span_rules) == "long_span"


def test_drop_hours_channel():
    cols = ["ON_STREAM_HRS", "AVG_WHP_P", "AVG_WHT_P"]
    X = np.arange(2 * 10 * 3, dtype=float).reshape(2, 10, 3)
    X2, cols2 = drop_feature_channel(X, cols, "ON_STREAM_HRS")
    assert cols2 == ["AVG_WHP_P", "AVG_WHT_P"]
    assert X2.shape == (2, 10, 2)


def test_hours_only_last_day():
    cols = ["ON_STREAM_HRS", "AVG_WHP_P"]
    X = np.zeros((3, 10, 2))
    X[:, -1, 0] = [1, 2, 3]
    h = hours_only_last_day(X, cols)
    assert h.shape == (3, 1)
    assert np.allclose(h.ravel(), [1, 2, 3])


def test_metrics_insufficient_n():
    y = np.array([1.0, 2.0])
    p = np.array([1.1, 1.9])
    wells = np.array(["W", "W"])
    rows = metrics_records(y, p, wells, model_name="m", split_scope="validation", min_n=30)
    assert rows[0]["insufficient_n"] is True
    assert rows[0]["metrics_status"] == "insufficient_n"
    assert np.isnan(rows[0]["MAE"])
