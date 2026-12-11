"""Tests for train/val temporal distribution audit helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.diagnostics.a1_train_temporal_distribution import (
    compare_train_val,
    distribution_summary,
    verify_sequence_invariants,
    window_row_from_sample,
)
from src.diagnostics.a1_temporal_sensitivity import window_temporal_stats


def test_verify_aligned_sample():
    sample = {
        "well": "W1",
        "date": pd.Timestamp("2015-01-10"),
        "window_dates": list(pd.date_range("2015-01-01", periods=10, freq="D")),
        "y": 1.0,
        "split": "train",
    }
    inv = verify_sequence_invariants(sample)
    assert inv["ok"] is True
    assert inv["target_aligned_with_final_date"] is True


def test_verify_misaligned_raises_issue():
    sample = {
        "well": "W1",
        "date": pd.Timestamp("2015-01-11"),
        "window_dates": list(pd.date_range("2015-01-01", periods=10, freq="D")),
        "y": 1.0,
        "split": "train",
    }
    inv = verify_sequence_invariants(sample)
    assert inv["ok"] is False
    assert "final_window_date_ne_pred_date" in inv["issues"]


def test_distribution_summary_thresholds():
    rows = []
    # contiguous
    for i in range(5):
        rows.append(
            {
                "split": "train",
                "well": "W1",
                "calendar_span_days": 9.0,
                "max_gap_days": 1.0,
                "max_gap_gt_1": False,
                "max_gap_gt_3": False,
                "max_gap_gt_7": False,
                "span_gt_10": False,
                "span_gt_14": False,
                "has_shutin_in_window": False,
                "bridges_missing_calendar_dates": False,
            }
        )
    # irregular
    rows.append(
        {
            "split": "train",
            "well": "W1",
            "calendar_span_days": 21.0,
            "max_gap_days": 12.0,
            "max_gap_gt_1": True,
            "max_gap_gt_3": True,
            "max_gap_gt_7": True,
            "span_gt_10": True,
            "span_gt_14": True,
            "has_shutin_in_window": True,
            "bridges_missing_calendar_dates": True,
        }
    )
    df = pd.DataFrame(rows)
    s = distribution_summary(df, split="train", well="ALL")
    assert s["n_windows"] == 6
    assert s["n_max_gap_gt_1"] == 1
    assert s["n_span_gt_14"] == 1
    assert abs(s["pct_max_gap_gt_1"] - 100.0 / 6) < 1e-6


def test_compare_train_val_material_difference():
    summary = pd.DataFrame(
        [
            {
                "split": "train",
                "well": "ALL",
                "n_windows": 100,
                "pct_max_gap_gt_1": 7.0,
                "pct_span_gt_10": 2.0,
                "calendar_span_max": 21.0,
                "max_gap_max": 12.0,
            },
            {
                "split": "val",
                "well": "ALL",
                "n_windows": 50,
                "pct_max_gap_gt_1": 0.0,
                "pct_span_gt_10": 0.0,
                "calendar_span_max": 9.0,
                "max_gap_max": 1.0,
            },
        ]
    )
    c = compare_train_val(summary)
    assert c["comparable"] is True
    assert c["material_difference"] is True
    assert c["val_has_any_irregular_gap"] is False


def test_window_row_bridge_flag():
    panel = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1"] * 3,
            "DATEPRD": pd.to_datetime(["2015-01-01", "2015-01-02", "2015-01-10"]),
            "is_operating": [True, False, True],
            "ON_STREAM_HRS": [24.0, 0.0, 24.0],
            "BORE_OIL_VOL": [1.0, 0.0, 2.0],
        }
    )
    sample = {
        "well": "W1",
        "date": pd.Timestamp("2015-01-10"),
        "window_dates": list(pd.to_datetime(["2015-01-01", "2015-01-02", "2015-01-10"])),
        "y": 2.0,
        "split": "train",
    }
    row = window_row_from_sample(sample, panel, sample_idx=0)
    assert row["bridges_missing_calendar_dates"] is True
    assert row["n_missing_calendar_days_in_span"] == 7
    assert row["has_shutin_in_window"] is True
    assert row["max_gap_gt_1"] is True
    assert row["target_aligned"] is True
