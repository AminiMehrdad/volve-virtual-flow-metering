"""
Tabular-to-image conversion with train-only feature arrangement.

Leakage rule:
- Feature order / layout is fit on TRAIN only (e.g., by correlation with target on train).
- The frozen layout is applied unchanged to val/test.
- Neighboring pixels are artificial adjacency, NOT geological spatial structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.transforms import next_square, pad_feature_matrix


@dataclass
class Tab2ImgConverter:
    feature_columns: List[str]
    arrangement: List[str] = field(default_factory=list)
    side: Optional[int] = None

    def fit(self, df_train: pd.DataFrame, target_col: str) -> "Tab2ImgConverter":
        # Default: order by |corr| with target on TRAIN only.
        corrs = []
        y = df_train[target_col].astype(float)
        for c in self.feature_columns:
            corr = df_train[c].astype(float).corr(y)
            corrs.append((c, 0.0 if pd.isna(corr) else abs(float(corr))))
        corrs.sort(key=lambda t: t[1], reverse=True)
        self.arrangement = [c for c, _ in corrs]
        self.side = int(np.sqrt(next_square(len(self.arrangement))))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.arrangement or self.side is None:
            raise RuntimeError("Tab2ImgConverter must be fit on train before transform")
        x = df[self.arrangement].astype(float).to_numpy()
        return pad_feature_matrix(x, self.side)

    def describe(self) -> dict:
        return {
            "n_features": len(self.arrangement),
            "side": self.side,
            "image_shape": [self.side, self.side] if self.side else None,
            "arrangement": self.arrangement,
            "note": "Artificial feature adjacency; not physical spatial structure.",
        }
