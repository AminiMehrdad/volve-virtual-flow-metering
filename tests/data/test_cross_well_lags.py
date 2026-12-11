"""Ensure lag features never mix values across wells."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.clean import add_operating_flags
from src.data.features import (
    add_oil_lags_per_well,
    add_operating_rate_lags_per_well,
    add_rate_per_hour,
)


def _two_wells():
    rows = []
    # Well A rates/oil distinct from Well B
    for i in range(15):
        rows.append(
            {
                "WELL_BORE_CODE": "A",
                "DATEPRD": pd.Timestamp("2010-01-01") + pd.Timedelta(days=i),
                "ON_STREAM_HRS": 24 if i not in (5, 6, 7) else 0,
                "BORE_OIL_VOL": 1000 + i,
            }
        )
    for i in range(15):
        rows.append(
            {
                "WELL_BORE_CODE": "B",
                "DATEPRD": pd.Timestamp("2010-01-01") + pd.Timedelta(days=i),
                "ON_STREAM_HRS": 24,
                "BORE_OIL_VOL": 10 + i,  # completely different scale
            }
        )
    return pd.DataFrame(rows)


def test_oil_lags_no_cross_well():
    df = _two_wells()
    out, _ = add_oil_lags_per_well(df, lags=[1, 2, 3])
    a = out[out.WELL_BORE_CODE == "A"].sort_values("DATEPRD")
    b = out[out.WELL_BORE_CODE == "B"].sort_values("DATEPRD")
    # lag1 for A day i equals A oil day i-1, never B
    assert np.allclose(
        a["BORE_OIL_VOL_lag1"].iloc[1:].to_numpy(),
        a["BORE_OIL_VOL"].iloc[:-1].to_numpy(),
    )
    assert np.allclose(
        b["BORE_OIL_VOL_lag1"].iloc[1:].to_numpy(),
        b["BORE_OIL_VOL"].iloc[:-1].to_numpy(),
    )
    # A lags must not equal B oils
    assert not np.allclose(
        a["BORE_OIL_VOL_lag1"].iloc[1:].to_numpy(),
        b["BORE_OIL_VOL"].iloc[:-1].to_numpy(),
    )


def test_operating_rate_lags_skip_shutins_within_well_only():
    df = add_operating_flags(_two_wells())
    df["exclude_from_rate_per_hour"] = False
    df = add_rate_per_hour(df)
    out, _ = add_operating_rate_lags_per_well(df, lags=[1, 2])
    a = out[out.WELL_BORE_CODE == "A"].sort_values("DATEPRD").reset_index(drop=True)
    # Operating days indices in A: 0-4, then shut 5-7, then 8-14
    # On day 8 (first op after shut), lag1 should be rate of day 4 (last operating), not shut days
    rate_day4 = a.loc[4, "rate_per_hour"]
    assert a.loc[8, "rate_per_hour_lag1_operating"] == pytest.approx(rate_day4)
    # Ensure B never appears: A's lag values are large (~40+ Sm3/h), B rates ~0.4
    a_lags = a["rate_per_hour_lag1_operating"].dropna()
    assert (a_lags > 5).all()
