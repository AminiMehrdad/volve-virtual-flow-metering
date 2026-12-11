"""Tests for R2 vs skill algebra and orifice definition integrity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.physical_a1 import add_physical_a1_features
from src.utils.metrics import assert_r2_identity, regression_metrics


def test_skill_vs_eval_mean_equals_r2():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([12.0, 18.0, 33.0, 37.0])
    eval_mean = np.full_like(y, y.mean())
    m = regression_metrics(y, pred, eval_mean)
    assert_r2_identity(m)
    # skill vs eval-mean reference == R2
    assert m["skill_vs_persistence"] == pytest.approx(m["R2"])


def test_positive_skill_negative_r2_when_train_mean_far():
    """Classic LOWO illusion: beat a bad train-mean but lose to eval variance."""
    y = np.array([100.0, 110.0, 90.0, 105.0])  # held-out well ~100
    pred = np.array([80.0, 85.0, 75.0, 82.0])  # biased but closer than 500
    train_mean = np.full_like(y, 500.0)  # other wells' mean
    m = regression_metrics(y, pred, train_mean)
    assert m["R2"] < 0
    assert m["skill_vs_persistence"] > 0


def test_r2_identity_with_var():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.5, 2.5, 2.0])
    m = regression_metrics(y, pred)
    assert_r2_identity(m)
    assert m["R2"] == pytest.approx(1.0 - m["MSE"] / m["var_y"])


def test_orifice_proxy_matches_definition():
    df = add_physical_a1_features(
        pd.DataFrame(
            {
                "is_operating": [True],
                "ON_STREAM_HRS": [24.0],
                "AVG_WHP_P": [40.0],
                "AVG_WHT_P": [70.0],
                "AVG_CHOKE_SIZE_P": [50.0],
                "AVG_DP_TUBING": [100.0],
                "DP_CHOKE_SIZE": [16.0],
                "AVG_DOWNHOLE_PRESSURE": [140.0],
                "AVG_DOWNHOLE_TEMPERATURE": [90.0],
            }
        )
    )
    expected = (50.0 / 100.0) * np.sqrt(16.0)
    assert df["orifice_proxy"].iloc[0] == pytest.approx(expected)
