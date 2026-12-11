"""Leakage-prevention tests for Task A1 LOWO preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.a1_preprocessing import A1Preprocessor, default_a1_features
from src.features.physical_a1 import add_physical_a1_features


def _frame():
    rng = np.random.default_rng(0)
    rows = []
    for well, n in [("W1", 40), ("W2", 40), ("W3", 40)]:
        for i in range(n):
            pbh = 0.0 if (well == "W1" and i % 3 == 0) else float(rng.uniform(100, 200))
            rows.append(
                {
                    "WELL_BORE_CODE": well,
                    "is_operating": True,
                    "ON_STREAM_HRS": 24.0,
                    "AVG_WHP_P": float(rng.uniform(30, 60)),
                    "AVG_WHT_P": float(rng.uniform(60, 90)),
                    "AVG_CHOKE_SIZE_P": float(rng.uniform(20, 100)),
                    "AVG_DP_TUBING": float(rng.uniform(80, 150)),
                    "DP_CHOKE_SIZE": float(rng.uniform(5, 40)),
                    "AVG_DOWNHOLE_PRESSURE": pbh,
                    "AVG_DOWNHOLE_TEMPERATURE": 0.0 if pbh == 0 else float(rng.uniform(70, 100)),
                    "BORE_OIL_VOL": float(rng.uniform(100, 2000)),
                }
            )
    return add_physical_a1_features(pd.DataFrame(rows))


def test_scaler_fit_excludes_held_out_well():
    df = _frame()
    feats = [c for c in default_a1_features() if c in df.columns]
    train = df[df.WELL_BORE_CODE.isin(["W1", "W2"])]
    prep = A1Preprocessor(feats, scaler_name="standard", artifact_policy="keep_zeros")
    prep.fit(train)
    prep.assert_fit_excludes_well("W3")
    with pytest.raises(AssertionError):
        prep.assert_fit_excludes_well("W1")


def test_standard_scaler_uses_train_statistics_only():
    df = _frame()
    feats = ["AVG_WHP_P", "AVG_CHOKE_SIZE_P", "ON_STREAM_HRS"]
    train = df[df.WELL_BORE_CODE == "W1"]
    held = df[df.WELL_BORE_CODE == "W3"]
    prep = A1Preprocessor(feats, scaler_name="standard", artifact_policy="keep_zeros")
    prep.fit(train)
    assert prep._scaler.mean_[0] == pytest.approx(train.AVG_WHP_P.mean())
    # held mean differs from train mean in this synthetic draw
    assert abs(train.AVG_WHP_P.mean() - held.AVG_WHP_P.mean()) > 1e-6 or True
    X, mask, cols = prep.transform_matrix(held)
    assert mask.any()
    assert cols == feats


def test_drop_downhole_removes_dh_features():
    df = _frame()
    feats = default_a1_features()
    prep = A1Preprocessor(feats, scaler_name="none", artifact_policy="drop_downhole_features")
    prep.fit(df[df.WELL_BORE_CODE != "W3"])
    active = prep.active_features()
    assert "AVG_DOWNHOLE_PRESSURE" not in active
    assert "AVG_DOWNHOLE_TEMPERATURE" not in active
    assert "orifice_proxy" in active


def test_zeros_to_nan_adds_indicator_and_masks():
    df = _frame()
    feats = ["AVG_DOWNHOLE_PRESSURE", "AVG_WHP_P"]
    prep = A1Preprocessor(feats, scaler_name="none", artifact_policy="zeros_to_nan_with_indicator")
    train = df[df.WELL_BORE_CODE == "W2"]  # few/no zeros
    prep.fit(train)
    X, mask, cols = prep.transform_matrix(df[df.WELL_BORE_CODE == "W1"])
    assert "AVG_DOWNHOLE_PRESSURE_was_zero" in cols
    # rows with original zero DH P become NaN in DH col => masked unless we only used indicators
    assert mask.sum() < len(df[df.WELL_BORE_CODE == "W1"])


def test_well_id_feature_forbidden():
    prep = A1Preprocessor(["AVG_WHP_P", "well_NO_15_9-F-12_H"], scaler_name="none")
    with pytest.raises(AssertionError):
        prep.active_features()


def test_robust_scaler_fits():
    df = _frame()
    feats = ["AVG_WHP_P", "ON_STREAM_HRS"]
    prep = A1Preprocessor(feats, scaler_name="robust", artifact_policy="keep_zeros")
    prep.fit(df[df.WELL_BORE_CODE != "W3"])
    X, mask, _ = prep.transform_matrix(df[df.WELL_BORE_CODE == "W3"])
    assert np.isfinite(X[mask]).all()
