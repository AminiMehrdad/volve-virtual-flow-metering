"""Automatic leakage tests for Task A / Task B feature provenance."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.leakage import (
    FeatureProvenance,
    LeakageError,
    assert_lags_are_per_well,
    assert_no_same_day_target_as_feature,
    assert_task_b_no_future_sensors,
)


def test_task_b_rejects_same_day_sensor():
    bad = [
        FeatureProvenance(
            name="AVG_WHP_P_at_tplus1",
            task="B",
            source_columns=["AVG_WHP_P"],
            max_allowed_offset=0,  # same day as prediction = leakage for Task B
        )
    ]
    with pytest.raises(LeakageError):
        assert_task_b_no_future_sensors(bad)


def test_task_b_allows_lagged_sensor_and_future_calendar():
    good = [
        FeatureProvenance(
            name="AVG_WHP_P_lag1",
            task="B",
            source_columns=["AVG_WHP_P"],
            max_allowed_offset=-1,
        ),
        FeatureProvenance(
            name="weekday_tplus1",
            task="B",
            source_columns=["DATEPRD"],
            max_allowed_offset=0,
            is_calendar_known_in_advance=True,
        ),
    ]
    assert_task_b_no_future_sensors(good)


def test_target_not_in_features():
    with pytest.raises(LeakageError):
        assert_no_same_day_target_as_feature(["AVG_WHP_P", "BORE_OIL_VOL"])


def test_lags_must_be_per_well():
    with pytest.raises(LeakageError):
        assert_lags_are_per_well(False)
    assert_lags_are_per_well(True)
