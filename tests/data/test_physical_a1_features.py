"""Tests for Task A1 physical features and temporal / forbidden-column rules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.physical_a1 import (
    A1_BASE_SENSORS,
    PHYSICAL_FEATURE_RATIONALE,
    a1_feature_sets,
    add_physical_a1_features,
    assert_no_forbidden_columns,
    physical_feature_names,
)


def _toy():
    return pd.DataFrame(
        {
            "is_operating": [True, True, False, True],
            "ON_STREAM_HRS": [24.0, 12.0, 0.0, 24.0],
            "AVG_WHP_P": [40.0, 50.0, 10.0, 45.0],
            "AVG_WHT_P": [70.0, 75.0, 20.0, 72.0],
            "AVG_CHOKE_SIZE_P": [50.0, 100.0, 5.0, 80.0],
            "AVG_DP_TUBING": [100.0, 110.0, 0.0, 105.0],
            "DP_CHOKE_SIZE": [16.0, 25.0, 1.0, 20.0],
            "AVG_DOWNHOLE_PRESSURE": [140.0, 0.0, 0.0, 150.0],
            "AVG_DOWNHOLE_TEMPERATURE": [90.0, 0.0, 0.0, 95.0],
        }
    )


def test_rationale_covers_all_engineered_features():
    df = add_physical_a1_features(_toy())
    for name in physical_feature_names():
        assert name in df.columns
        assert name in PHYSICAL_FEATURE_RATIONALE


def test_orifice_proxy_formula():
    df = add_physical_a1_features(_toy())
    expected = (50.0 / 100.0) * np.sqrt(16.0)
    assert df["orifice_proxy"].iloc[0] == pytest.approx(expected)


def test_pressure_recon_and_flags():
    df = add_physical_a1_features(_toy())
    assert df["P_bh_minus_whp"].iloc[0] == pytest.approx(100.0)
    assert df["P_whp_plus_dp_tubing"].iloc[0] == pytest.approx(140.0)
    assert df["P_recon_error"].iloc[0] == pytest.approx(0.0)
    # row1 operating with zero DH pressure
    assert df["dh_pressure_zero_flag"].iloc[1] == 1.0
    assert df["dh_temp_zero_flag"].iloc[1] == 1.0
    # shut-in zero should not flag as operating artifact
    assert df["dh_pressure_zero_flag"].iloc[2] == 0.0


def test_no_fluid_volumes_in_a1_sets():
    for name, cols in a1_feature_sets().items():
        assert_no_forbidden_columns(cols)
        assert "BORE_GAS_VOL" not in cols
        assert "BORE_WAT_VOL" not in cols
        assert not any(c.startswith("BORE_OIL_VOL") for c in cols)


def test_assert_forbidden_raises():
    with pytest.raises(AssertionError):
        assert_no_forbidden_columns(["AVG_WHP_P", "BORE_GAS_VOL"])


def test_same_day_sensors_are_base_set():
    # Task A VFM may use same-day sensors; ensure base list matches research brief
    for c in [
        "AVG_WHP_P",
        "AVG_WHT_P",
        "AVG_CHOKE_SIZE_P",
        "AVG_DP_TUBING",
        "DP_CHOKE_SIZE",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_DOWNHOLE_TEMPERATURE",
        "ON_STREAM_HRS",
    ]:
        assert c in A1_BASE_SENSORS


def test_engineered_features_do_not_use_future_oil():
    """Physical A1 transform must not require oil/gas/water columns."""
    df = _toy()  # no oil columns
    out = add_physical_a1_features(df)
    assert "orifice_proxy" in out.columns
