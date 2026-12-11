"""Window leakage tests for Task A / Task B and bidirectional constraint."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.windows import (
    WindowLeakageError,
    WindowSpec,
    assert_bidirectional_only_inside_past_window,
    assert_window_has_no_future,
    build_calendar_windows_for_well,
    window_day_offsets,
)


def test_task_a_offsets_are_t_minus_9_to_t():
    spec = WindowSpec(length=10, predict_offset=0)
    assert window_day_offsets(spec) == list(range(-9, 1))


def test_task_b_window_excludes_prediction_day_measurements():
    spec = WindowSpec(length=10, predict_offset=1)
    pred = pd.Timestamp("2015-01-10")
    t = pred - pd.Timedelta(days=1)
    win = [t + pd.Timedelta(days=o) for o in window_day_offsets(spec)]
    assert_window_has_no_future(win, pred, spec)
    assert win[-1] == t
    assert pred not in win


def test_future_day_in_window_raises():
    spec = WindowSpec(length=10, predict_offset=1)
    pred = pd.Timestamp("2015-01-10")
    t = pred - pd.Timedelta(days=1)
    win = [t + pd.Timedelta(days=o) for o in window_day_offsets(spec)]
    win[-1] = pred  # illegally include prediction day
    with pytest.raises(WindowLeakageError):
        assert_window_has_no_future(win, pred, spec)


def test_bidirectional_cannot_see_beyond_past_window():
    spec = WindowSpec(length=10, predict_offset=1)
    pred = pd.Timestamp("2015-01-10")
    t = pred - pd.Timedelta(days=1)
    win = [t + pd.Timedelta(days=o) for o in window_day_offsets(spec)]
    assert_bidirectional_only_inside_past_window(win, pred, spec)
    bad = list(win) + [pred]
    with pytest.raises(WindowLeakageError):
        assert_bidirectional_only_inside_past_window(bad, pred, spec)


def test_build_windows_task_b():
    dates = pd.date_range("2015-01-01", periods=20, freq="D")
    spec = WindowSpec(length=10, predict_offset=1)
    wins = build_calendar_windows_for_well(dates, spec)
    assert len(wins) > 0
    for w in wins:
        assert_window_has_no_future(w["window_dates"], w["prediction_date"], spec)
