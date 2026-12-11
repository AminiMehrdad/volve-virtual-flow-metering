"""Regression metrics with R2 identity, skill scores, and block-bootstrap CIs."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def regression_metrics(y_true, y_pred, y_persist: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred shape mismatch")
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float).ravel()
        mask &= np.isfinite(y_persist)
        y_persist = y_persist[mask]
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = len(y_true)
    if n == 0:
        return {
            "R2": float("nan"),
            "MAE": float("nan"),
            "MSE": float("nan"),
            "RMSE": float("nan"),
            "WAPE": float("nan"),
            "MASE": float("nan"),
            "skill_vs_persistence": float("nan"),
            "n": 0,
            "var_y": float("nan"),
        }
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(mse))
    var_y = float(np.var(y_true))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot
    denom = float(np.sum(np.abs(y_true)))
    wape = float("nan") if denom == 0 else float(np.sum(np.abs(err)) / denom)

    mase = float("nan")
    skill = float("nan")
    if y_persist is not None and n > 0:
        persist_err = y_persist - y_true
        mae_p = float(np.mean(np.abs(persist_err)))
        mse_p = float(np.mean(persist_err**2))
        mase = float("nan") if mae_p == 0 else mae / mae_p
        skill = float("nan") if mse_p == 0 else 1.0 - mse / mse_p

    return {
        "R2": r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "WAPE": wape,
        "MASE": mase,
        "skill_vs_persistence": skill,
        "n": int(n),
        "var_y": var_y,
    }


def assert_r2_identity(metrics: Dict[str, float], atol: float = 1e-8) -> None:
    n = metrics.get("n", 0)
    if n == 0 or not np.isfinite(metrics.get("var_y", np.nan)) or metrics["var_y"] == 0:
        return
    expected = 1.0 - metrics["MSE"] / metrics["var_y"]
    if abs(metrics["R2"] - expected) > atol:
        raise AssertionError(
            f"R2 identity failed: R2={metrics['R2']} vs 1-MSE/Var={expected}"
        )


def block_bootstrap_ci(
    y_true,
    y_pred,
    metric: str = "R2",
    n_resamples: int = 500,
    block_length: int = 7,
    seed: int = 42,
    ci_level: float = 0.95,
    y_persist=None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yp = None
    if y_persist is not None:
        yp = np.asarray(y_persist, dtype=float).ravel()
        mask &= np.isfinite(yp)
        yp = yp[mask]
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = len(y_true)
    point = regression_metrics(y_true, y_pred, yp)[metric]
    if n < block_length * 2:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "n": n}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    stats = []
    for _ in range(n_resamples):
        starts = rng.integers(0, n - block_length + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n]
        m = regression_metrics(
            y_true[idx], y_pred[idx], None if yp is None else yp[idx]
        )
        stats.append(m[metric])
    alpha = 1.0 - ci_level
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "n": n}
