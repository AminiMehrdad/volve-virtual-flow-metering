"""Tests for shut-in / partial flags, hours policy, trim, F-1C WI handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.clean import (
    add_operating_flags,
    add_run_length_and_days_since_operating,
    apply_hours_gt_24_policy,
    find_midlife_shutin_runs,
    handle_f1c_wi_rows,
    trim_pre_and_end_of_life_runs,
)


def _toy():
    dates = pd.date_range("2010-01-01", periods=7, freq="D")
    hrs = [24, 24, 0, 0, 0, 12, 24]
    oil = [100, 110, 0, 0, 0, 50, 120]
    return pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1"] * 7,
            "DATEPRD": dates,
            "ON_STREAM_HRS": hrs,
            "BORE_OIL_VOL": oil,
            "WELL_TYPE": ["OP"] * 7,
        }
    )


def test_flags_basic():
    df = add_operating_flags(_toy())
    assert df["is_shutin"].tolist() == [False, False, True, True, True, False, False]
    assert df["is_partial"].tolist() == [False, False, False, False, False, True, False]


def test_run_length_and_days_since():
    df = add_operating_flags(_toy())
    df = add_run_length_and_days_since_operating(df)
    assert df.loc[df["is_shutin"], "run_length"].tolist() == [3, 3, 3]
    assert df.loc[df["is_shutin"], "days_since_last_operating"].tolist() == [1, 2, 3]


def test_hours_clip_and_exclude_separately():
    df = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1"] * 4,
            "DATEPRD": pd.to_datetime(
                ["2010-01-01", "2010-01-02", "2010-01-03", "2010-01-04"]
            ),
            "ON_STREAM_HRS": [24.2, 24.5, 25.0, 24.0],
            "BORE_OIL_VOL": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out, report, detail = apply_hours_gt_24_policy(df)
    assert report["n_clipped_24_lt_hrs_le_24_5"] == 2
    assert report["n_excluded_hrs_gt_24_5"] == 1
    assert out["ON_STREAM_HRS"].tolist() == [24.0, 24.0, 25.0, 24.0]
    assert out["hours_clipped_to_24"].tolist() == [True, True, False, False]
    assert out["exclude_from_rate_per_hour"].tolist() == [False, False, True, False]
    assert len(detail) == 3


def test_handle_f1c_keeps_producing_wi_as_suspect():
    df = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["NO 15/9-F-1 C", "NO 15/9-F-1 C"],
            "DATEPRD": pd.to_datetime(["2014-04-07", "2014-07-07"]),
            "WELL_TYPE": ["WI", "WI"],
            "ON_STREAM_HRS": [0.0, 24.0],
            "BORE_OIL_VOL": [0.0, 522.0],
        }
    )
    kept, excl = handle_f1c_wi_rows(df)
    assert len(excl) == 1
    assert excl.iloc[0]["DATEPRD"] == pd.Timestamp("2014-04-07")
    assert len(kept) == 1
    assert kept.iloc[0]["DATEPRD"] == pd.Timestamp("2014-07-07")
    assert bool(kept.iloc[0]["label_suspect"]) is True
    assert kept.iloc[0]["WELL_TYPE"] == "OP"


def test_trim_pre_and_end_keeps_midlife():
    # lead 3 shut, mid 2 op, mid shut 3, op 2, trail shut 4
    hrs = [0, 0, 0, 24, 24, 0, 0, 0, 24, 24, 0, 0, 0, 0]
    oil = [0] * 3 + [10, 10] + [0] * 3 + [10, 10] + [0] * 4
    df = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1"] * len(hrs),
            "DATEPRD": pd.date_range("2010-01-01", periods=len(hrs), freq="D"),
            "ON_STREAM_HRS": hrs,
            "BORE_OIL_VOL": oil,
        }
    )
    df = add_operating_flags(df)
    trimmed, log = trim_pre_and_end_of_life_runs(df)
    assert set(log["reason"]) == {"pre_production", "end_of_life"}
    assert len(trimmed) == 7  # removed 3 lead + 4 trail
    mid = find_midlife_shutin_runs(trimmed, min_days=2)
    assert len(mid) == 1
    assert int(mid.iloc[0]["length_days"]) == 3
