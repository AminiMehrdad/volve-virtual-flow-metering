"""Stage 1b metrics. WAPE is the primary score. Skill is against an A1 reference."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def wape(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    err = np.abs(np.asarray(y_pred, dtype=float).ravel() - y)
    denom = float(np.sum(np.abs(y)))
    if denom == 0.0 or len(y) == 0:
        return float("nan")
    return float(np.sum(err) / denom)


def nmae(y_true, y_pred) -> float:
    """MAE divided by the mean of y. Equals WAPE when every y is positive."""
    y = np.asarray(y_true, dtype=float).ravel()
    if len(y) == 0:
        return float("nan")
    mu = float(np.mean(y))
    if mu == 0.0:
        return float("nan")
    mae = float(np.mean(np.abs(np.asarray(y_pred, dtype=float).ravel() - y)))
    return mae / mu


def r2_score(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    err = np.asarray(y_pred, dtype=float).ravel() - y
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - float(np.sum(err**2)) / ss_tot


def error_metrics(y_true, y_pred) -> Dict[str, float]:
    """MAE, MSE, RMSE, and R² on the finite pairs. RMSE is the square root of MSE."""
    y = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if y.shape != pred.shape:
        raise ValueError("y_true and y_pred shape mismatch")
    mask = np.isfinite(y) & np.isfinite(pred)
    y = y[mask]
    pred = pred[mask]
    n = int(len(y))
    if n == 0:
        return {"n": 0, "MAE": float("nan"), "MSE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    err = pred - y
    mse = float(np.mean(err**2))
    return {
        "n": n,
        "MAE": float(np.mean(np.abs(err))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y, pred),
    }


def split_error_row(source: str, information_set: str, model: str, split: str, y_true, y_pred) -> dict:
    """One evaluation row. `split` is train, validation, or test. Not a model-selection score."""
    names = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
    if split not in names:
        raise KeyError(split)
    return {
        "source": source,
        "information_set": information_set,
        "model": model,
        "split": names[split],
        **error_metrics(y_true, y_pred),
    }


def per_well_scores(y_true, y_pred, wells: Sequence) -> List[dict]:
    y = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    wells = np.asarray(wells).astype(str)
    rows = []
    for well in sorted(set(wells.tolist())):
        mask = wells == well
        yy, pp = y[mask], pred[mask]
        rows.append(
            {
                "well": well,
                "n": int(mask.sum()),
                "WAPE": wape(yy, pp),
                "nMAE": nmae(yy, pp),
                "R2": r2_score(yy, pp),
                "var_y": float(np.var(yy)) if mask.sum() else float("nan"),
                "mean_error": float(np.mean(pp - yy)) if mask.sum() else float("nan"),
            }
        )
    return rows


def macro_wape(y_true, y_pred, wells: Sequence) -> float:
    rows = [r for r in per_well_scores(y_true, y_pred, wells) if r["n"] > 0]
    if not rows:
        return float("nan")
    return float(np.nanmean([r["WAPE"] for r in rows]))


def debiased_r2(y_true, y_pred, wells: Sequence) -> List[dict]:
    """R² after subtracting the per-well mean error. Diagnostic only, not a model."""
    y = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    wells = np.asarray(wells).astype(str)
    rows = []
    for well in sorted(set(wells.tolist())):
        mask = wells == well
        bias = float(np.mean(pred[mask] - y[mask]))
        adjusted = pred[mask] - bias
        rows.append(
            {
                "well": well,
                "n": int(mask.sum()),
                "bias": bias,
                "R2": r2_score(y[mask], pred[mask]),
                "R2_after_removing_bias": r2_score(y[mask], adjusted),
                "var_y": float(np.var(y[mask])),
            }
        )
    return rows


def skill(model_wape: float, reference_wape: float) -> float:
    if not np.isfinite(model_wape) or not np.isfinite(reference_wape) or reference_wape == 0.0:
        return float("nan")
    return 1.0 - float(model_wape) / float(reference_wape)


def format_skill(value: float) -> str:
    if value is None or not np.isfinite(value):
        return ""
    if float(value) < -10.0:
        return "<-10"
    return f"{float(value):.3f}"


def win_loss(model_wape: float, reference_wape: float) -> str:
    if not np.isfinite(model_wape) or not np.isfinite(reference_wape):
        return ""
    if model_wape < reference_wape:
        return "W"
    if model_wape > reference_wape:
        return "L"
    return "T"


def paired_abs_diff(y_true, y_pred, y_ref) -> np.ndarray:
    """Per-day |error| of the model minus |error| of the reference. Negative favors the model."""
    y = np.asarray(y_true, dtype=float).ravel()
    return np.abs(np.asarray(y_pred, dtype=float).ravel() - y) - np.abs(np.asarray(y_ref, dtype=float).ravel() - y)


def block_bootstrap_mean_ci(
    values,
    wells,
    dates,
    block_length: int,
    n_resamples: int = 1000,
    seed: int = 0,
    ci_level: float = 0.95,
) -> Dict[str, float]:
    """Mean of a per-day series. Blocks are consecutive samples within one well."""
    values = np.asarray(values, dtype=float).ravel()
    wells = np.asarray(wells).astype(str)
    pieces = []
    for well in sorted(set(wells.tolist())):
        idx = np.where(wells == well)[0]
        idx = idx[np.argsort(pd.to_datetime(np.asarray(dates)[idx]).to_numpy(), kind="mergesort")]
        pieces.append(idx)
    point = float(np.mean(values))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples, dtype=float)
    for draw in range(n_resamples):
        sampled = []
        for idx in pieces:
            sampled.append(_resample_blocks(idx, block_length, rng))
        chosen = np.concatenate(sampled)
        stats[draw] = float(np.mean(values[chosen]))
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(values)), "block_length": int(block_length)}


def _resample_blocks(idx: np.ndarray, block_length: int, rng: np.random.Generator) -> np.ndarray:
    n = len(idx)
    if n == 0:
        return idx
    length = max(1, min(int(block_length), n))
    n_blocks = int(np.ceil(n / length))
    starts = rng.integers(0, n - length + 1, size=n_blocks)
    chosen = np.concatenate([idx[s : s + length] for s in starts])[:n]
    return chosen


def choose_lowest(scores: Dict[str, Iterable[float]], tie_order: Sequence[str]) -> tuple[str, float]:
    """Lowest mean score. Ties follow tie_order, earlier names winning."""
    rank = {name: i for i, name in enumerate(tie_order)}

    def key(name: str):
        if name not in rank:
            raise KeyError(f"{name} is missing from the tie order")
        return (float(np.mean(list(scores[name]))), rank[name])

    winner = min(scores, key=key)
    return winner, float(np.mean(list(scores[winner])))
