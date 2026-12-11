"""
Train-only transforms.

Scaler / imputation / tab2img layout MUST be fit on train rows only,
then applied to val/test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainOnlyScaler:
    columns: List[str]
    scaler: StandardScaler = field(default_factory=StandardScaler)

    def fit(self, df_train: pd.DataFrame) -> "TrainOnlyScaler":
        self.scaler.fit(df_train[self.columns].astype(float))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[self.columns] = self.scaler.transform(out[self.columns].astype(float))
        return out


@dataclass
class CausalImputer:
    """Fill NaNs using past values only (ffill within well). No next-day means."""

    columns: List[str]
    well_col: str = "WELL_BORE_CODE"

    def fit(self, df_train: pd.DataFrame) -> "CausalImputer":
        # No global statistics required for ffill; keep hook for train-only medians later.
        self._train_medians = {
            c: float(df_train[c].median(skipna=True)) for c in self.columns
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values([self.well_col, "DATEPRD"]).copy()
        for c in self.columns:
            out[c] = out.groupby(self.well_col)[c].ffill()
            # Only if still missing at series start: train median (not test median)
            out[c] = out[c].fillna(self._train_medians[c])
        return out


def next_square(n: int) -> int:
    s = int(np.ceil(np.sqrt(n)))
    return s * s


def pad_feature_matrix(x: np.ndarray, side: int) -> np.ndarray:
    """Pad feature vectors to side*side then reshape to images (N, side, side)."""
    n, d = x.shape
    target = side * side
    if d > target:
        raise ValueError(f"n_features={d} exceeds image slots {target}")
    if d < target:
        pad = np.zeros((n, target - d), dtype=x.dtype)
        x = np.concatenate([x, pad], axis=1)
    return x.reshape(n, side, side)
