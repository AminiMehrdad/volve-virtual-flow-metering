"""Residual target transforms must round-trip without future info."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.targets import (
    inverse_residual_delta,
    inverse_residual_log_ratio,
    inverse_residual_ratio,
    residual_delta,
    residual_log_ratio,
    residual_ratio,
)


def test_delta_roundtrip():
    y = np.array([10.0, 20.0, 30.0])
    base = np.array([5.0, 10.0, 15.0])
    d = residual_delta(y, base)
    y2 = inverse_residual_delta(d, base)
    np.testing.assert_allclose(y2, y)


def test_ratio_roundtrip():
    y = np.array([10.0, 20.0, 30.0])
    base = np.array([5.0, 10.0, 15.0])
    r = residual_ratio(y, base)
    y2 = inverse_residual_ratio(r, base)
    np.testing.assert_allclose(y2, y)


def test_log_ratio_roundtrip():
    y = np.array([10.0, 20.0, 30.0])
    base = np.array([5.0, 10.0, 15.0])
    z = residual_log_ratio(y, base)
    y2 = inverse_residual_log_ratio(z, base)
    np.testing.assert_allclose(y2, y)


def test_zero_base_is_nan():
    y = np.array([10.0])
    base = np.array([0.0])
    r = residual_ratio(y, base)
    assert np.isnan(r[0])


def test_no_future_in_definition():
    # residual uses only last_operating_rate (past) and y_next; no t+1 sensors
    y_next = np.array([12.0])
    last = np.array([10.0])  # known at end of day t
    r = residual_ratio(y_next, last)
    assert r[0] == pytest.approx(1.2)
