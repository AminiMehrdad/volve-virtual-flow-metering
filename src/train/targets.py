"""Task B target transforms with exact invertible round-trip (no future info)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def residual_delta(y_next: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    """delta = rate_{t+1} - last_operating_rate (causal last rate only)."""
    return np.asarray(y_next, dtype=float) - np.asarray(last_operating_rate, dtype=float)


def inverse_residual_delta(delta: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    return np.asarray(delta, dtype=float) + np.asarray(last_operating_rate, dtype=float)


def residual_ratio(y_next: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    """r = rate_{t+1} / last_operating_rate (causal last rate only)."""
    y = np.asarray(y_next, dtype=float)
    base = np.asarray(last_operating_rate, dtype=float)
    out = np.full_like(y, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(base) & (base != 0)
    out[ok] = y[ok] / base[ok]
    return out


def residual_log_ratio(y_next: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    """log(rate_{t+1} / last_operating_rate)."""
    r = residual_ratio(y_next, last_operating_rate)
    out = np.full_like(r, np.nan, dtype=float)
    ok = np.isfinite(r) & (r > 0)
    out[ok] = np.log(r[ok])
    return out


def inverse_residual_ratio(residual: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    base = np.asarray(last_operating_rate, dtype=float)
    r = np.asarray(residual, dtype=float)
    return r * base


def inverse_residual_log_ratio(log_residual: np.ndarray, last_operating_rate: np.ndarray) -> np.ndarray:
    return np.exp(np.asarray(log_residual, dtype=float)) * np.asarray(last_operating_rate, dtype=float)


def roundtrip_ratio(y_next, last_operating_rate) -> Tuple[np.ndarray, np.ndarray]:
    r = residual_ratio(y_next, last_operating_rate)
    y_hat = inverse_residual_ratio(r, last_operating_rate)
    return r, y_hat
