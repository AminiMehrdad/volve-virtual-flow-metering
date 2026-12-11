"""Evaluation helpers (metrics + slice-wise reporting)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.utils.metrics import regression_metrics


def evaluate_predictions(
    y_true,
    y_pred,
    mask: Optional[np.ndarray] = None,
    slice_name: str = "all",
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if mask is not None:
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    out = regression_metrics(y_true, y_pred)
    out["slice"] = slice_name  # type: ignore[assignment]
    out["n"] = int(len(y_true))  # type: ignore[assignment]
    return out


def evaluate_with_and_without_shutins(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred: np.ndarray,
) -> Dict[str, Dict]:
    """Always report both slices; never hide shut-ins inside one average only."""
    y_true = df[y_true_col].to_numpy()
    shut = df["is_shut_in"].to_numpy() if "is_shut_in" in df.columns else np.zeros(len(df), bool)
    operating = ~shut
    return {
        "all_days": evaluate_predictions(y_true, y_pred, slice_name="all_days"),
        "operating_days": evaluate_predictions(
            y_true, y_pred, mask=operating, slice_name="operating_days"
        ),
        "shut_in_days": evaluate_predictions(
            y_true, y_pred, mask=shut, slice_name="shut_in_days"
        ),
    }
