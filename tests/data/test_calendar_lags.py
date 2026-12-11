"""Calendar-date lags must not behave like row shifts across gaps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.features import add_oil_lags_per_well, calendar_shift_per_well


def test_one_day_gap_uses_calendar_not_previous_row():
    # Observed: day1=10, day2 missing, day3=30
    df = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1", "W1"],
            "DATEPRD": pd.to_datetime(["2010-01-01", "2010-01-03"]),
            "BORE_OIL_VOL": [10.0, 30.0],
        }
    )
    lag1 = calendar_shift_per_well(df, "BORE_OIL_VOL", 1)
    # On 2010-01-03, calendar lag1 is value at 2010-01-02 = NaN (gap),
    # NOT the previous row's 10.
    assert np.isnan(lag1.iloc[1])

    # Row-based shift would incorrectly give 10 — prove calendar differs:
    row_based = df["BORE_OIL_VOL"].shift(1)
    assert row_based.iloc[1] == 10.0


def test_calendar_lag_matches_adjacent_days():
    df = pd.DataFrame(
        {
            "WELL_BORE_CODE": ["W1", "W1", "W1"],
            "DATEPRD": pd.to_datetime(["2010-01-01", "2010-01-02", "2010-01-03"]),
            "BORE_OIL_VOL": [10.0, 20.0, 30.0],
        }
    )
    out, _ = add_oil_lags_per_well(df, lags=[1, 2])
    assert out["BORE_OIL_VOL_lag1"].tolist()[1:] == pytest.approx([10.0, 20.0])
    assert out["BORE_OIL_VOL_lag2"].iloc[2] == pytest.approx(10.0)
