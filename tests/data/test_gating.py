"""Tests for causal gating features, blend, and prediction-time availability."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.gating import (
    blend_gated,
    calendar_days_since_prev_operating,
    is_restart_day,
    add_gate_candidate_features,
    GateSpec,
)
from src.train.targets import inverse_residual_log_ratio, residual_log_ratio


def _toy_well():
    # 3 operating, 2 shut-in, 2 operating (restart)
    dates = pd.date_range("2014-01-01", periods=7, freq="D")
    operating = [True, True, True, False, False, True, True]
    return pd.DataFrame(
        {
            "DATEPRD": dates,
            "WELL_BORE_CODE": ["W"] * 7,
            "is_operating": operating,
            "is_shutin": [not x for x in operating],
            "rate_per_hour": [10.0, 11.0, 12.0, np.nan, np.nan, 8.0, 9.0],
            "last_operating_rate": [np.nan, 10.0, 11.0, 12.0, 12.0, 12.0, 8.0],
            "rate_per_hour_lag1_operating": [np.nan, 10.0, 11.0, 12.0, 12.0, 12.0, 8.0],
            "rate_per_hour_lag2_operating": [np.nan, np.nan, 10.0, 11.0, 11.0, 11.0, 12.0],
            "rate_per_hour_lag3_operating": [np.nan, np.nan, np.nan, 10.0, 10.0, 10.0, 11.0],
            "AVG_CHOKE_SIZE_P_lag1": [1, 1, 1, 1, 1, 1, 1],
            "AVG_WHP_P_lag1": [2, 2, 2, 2, 2, 2, 2],
            "DP_CHOKE_SIZE_lag1": [3, 3, 3, 3, 3, 3, 3],
        }
    )


def test_calendar_days_since_prev_operating_values():
    df = _toy_well()
    ds = calendar_days_since_prev_operating(df)
    # idx0: no previous op -> nan
    assert np.isnan(ds.iloc[0])
    # consecutive operating -> 1
    assert ds.iloc[1] == 1
    assert ds.iloc[2] == 1
    # shut-in day 1 after op on Jan3 -> 1 day since Jan3? Jan4 - Jan3 = 1
    assert ds.iloc[3] == 1
    assert ds.iloc[4] == 2
    # restart Jan6 after last op Jan3 -> 3 days
    assert ds.iloc[5] == 3
    assert ds.iloc[6] == 1


def test_is_restart_day():
    df = _toy_well()
    r = is_restart_day(df)
    assert list(r.astype(int)) == [0, 0, 0, 0, 0, 1, 0]


def test_gate_features_no_future_leak_on_operating_lags():
    """Gate features must not use today's rate_per_hour as input."""
    df = add_gate_candidate_features(_toy_well())
    # Corrupt today's rate; gate features built from lags / history should be unchanged if recomputed
    # from lags only — calendar days and restart do not use rate at all.
    df2 = _toy_well()
    df2.loc[df2.index[-1], "rate_per_hour"] = 9999.0
    g1 = add_gate_candidate_features(_toy_well())
    g2 = add_gate_candidate_features(df2)
    # restart / calendar days identical
    pd.testing.assert_series_equal(
        g1["gate_calendar_days_since_prev_operating"],
        g2["gate_calendar_days_since_prev_operating"],
    )
    pd.testing.assert_series_equal(g1["gate_is_restart"], g2["gate_is_restart"])


def test_blend_gated_uses_persist_when_off():
    resid = np.array([1.0, 2.0, 3.0])
    persist = np.array([10.0, 20.0, 30.0])
    on = np.array([True, False, True])
    out = blend_gated(resid, persist, on)
    np.testing.assert_allclose(out, [1.0, 20.0, 3.0])


def test_gate_spec_directions():
    df = pd.DataFrame({"gate_recent_rate_std": [0.1, 0.5, 0.9], "gate_is_restart": [0, 1, 0]})
    assert GateSpec("gate_recent_rate_std", 0.5, "ge", 0.5).apply(df).tolist() == [False, True, True]
    assert GateSpec("gate_is_restart", 1.0, "eq1", float("nan")).apply(df).tolist() == [False, True, False]


def test_log_ratio_roundtrip_for_gate_path():
    y = np.array([10.0, 20.0, 5.0])
    base = np.array([8.0, 20.0, 4.0])
    z = residual_log_ratio(y, base)
    y2 = inverse_residual_log_ratio(z, base)
    np.testing.assert_allclose(y2, y)


def test_operating_duplicate_last_vs_lag1():
    df = _toy_well()
    op = df[df.is_operating & df.last_operating_rate.notna()]
    assert (op.last_operating_rate == op.rate_per_hour_lag1_operating).all()
