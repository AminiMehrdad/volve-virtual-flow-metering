"""
Leakage-safe preprocessing for Task A1 LOWO / pooled experiments.

Scalers and artifact decisions are fit on training rows only.
Never fit on held-out well statistics in LOWO.
Never use TEST for fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.features.physical_a1 import a1_feature_sets, assert_no_forbidden_columns

ScalerName = Literal["none", "standard", "robust"]
ArtifactPolicy = Literal[
    "keep_zeros",
    "zeros_to_nan_with_indicator",
    "drop_downhole_features",
]

DOWNHOLE_COLS = ["AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE"]
DOWNHOLE_DERIVED = [
    "P_bh_minus_whp",
    "P_whp_plus_dp_tubing",
    "P_recon_error",
    "temp_dh_minus_wh",
    "dh_pressure_zero_flag",
    "dh_temp_zero_flag",
]


@dataclass
class A1Preprocessor:
    feature_cols: List[str]
    scaler_name: ScalerName = "none"
    artifact_policy: ArtifactPolicy = "keep_zeros"
    _scaler: object = field(default=None, repr=False)
    _fit_wells: Optional[List[str]] = field(default=None, repr=False)
    _fit_n: int = field(default=0, repr=False)

    def _apply_artifact_policy(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.artifact_policy == "keep_zeros":
            return out
        if self.artifact_policy == "zeros_to_nan_with_indicator":
            for c in DOWNHOLE_COLS:
                if c not in out.columns:
                    continue
                zero = out[c].astype(float) <= 0
                ind = f"{c}_was_zero"
                out[ind] = zero.astype(float)
                out.loc[zero, c] = np.nan
            # recompute derived DH features if present
            if "AVG_WHP_P" in out.columns and "AVG_DOWNHOLE_PRESSURE" in out.columns:
                if "P_bh_minus_whp" in out.columns:
                    out["P_bh_minus_whp"] = out["AVG_DOWNHOLE_PRESSURE"] - out["AVG_WHP_P"]
                if "AVG_DP_TUBING" in out.columns and "P_recon_error" in out.columns:
                    out["P_recon_error"] = out["AVG_DOWNHOLE_PRESSURE"] - (
                        out["AVG_WHP_P"] + out["AVG_DP_TUBING"]
                    )
                if "P_whp_plus_dp_tubing" in out.columns and "AVG_DP_TUBING" in out.columns:
                    out["P_whp_plus_dp_tubing"] = out["AVG_WHP_P"] + out["AVG_DP_TUBING"]
            if "AVG_WHT_P" in out.columns and "AVG_DOWNHOLE_TEMPERATURE" in out.columns:
                if "temp_dh_minus_wh" in out.columns:
                    out["temp_dh_minus_wh"] = out["AVG_DOWNHOLE_TEMPERATURE"] - out["AVG_WHT_P"]
            return out
        if self.artifact_policy == "drop_downhole_features":
            # no row changes; feature list filtered in active_features()
            return out
        raise ValueError(self.artifact_policy)

    def active_features(self) -> List[str]:
        cols = list(self.feature_cols)
        if self.artifact_policy == "drop_downhole_features":
            drop = set(DOWNHOLE_COLS + DOWNHOLE_DERIVED)
            cols = [c for c in cols if c not in drop]
        if self.artifact_policy == "zeros_to_nan_with_indicator":
            for c in DOWNHOLE_COLS:
                ind = f"{c}_was_zero"
                if ind not in cols:
                    cols.append(ind)
        assert_no_forbidden_columns([c for c in cols if not c.endswith("_was_zero")])
        # forbid well id columns
        for c in cols:
            if c.startswith("well_") or c == "WELL_BORE_CODE":
                raise AssertionError(f"Well identifier feature forbidden: {c}")
        return cols

    def fit(self, train_df: pd.DataFrame, well_col: str = "WELL_BORE_CODE") -> "A1Preprocessor":
        """Fit scaler on train_df only (must not include held-out LOWO well or TEST)."""
        prepared = self._apply_artifact_policy(train_df)
        cols = [c for c in self.active_features() if c in prepared.columns]
        self.feature_cols = [c for c in self.feature_cols if True]  # keep original intent
        use_cols = cols
        tr = prepared.dropna(subset=use_cols)
        self._fit_n = int(len(tr))
        self._fit_wells = sorted(tr[well_col].unique().tolist()) if well_col in tr.columns else None
        x_fit = tr[use_cols].astype(float).to_numpy()
        if self.scaler_name == "none":
            self._scaler = None
        elif self.scaler_name == "standard":
            self._scaler = StandardScaler()
            self._scaler.fit(x_fit)
        elif self.scaler_name == "robust":
            self._scaler = RobustScaler()
            self._scaler.fit(x_fit)
        else:
            raise ValueError(self.scaler_name)
        return self

    def transform_matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Returns X, row_mask (True where all features finite), feature names.
        Does not impute targets. For zeros_to_nan policy, rows with NaN features are masked out
        unless indicator-only columns remain — we keep NaN rows masked for linear models.
        """
        prepared = self._apply_artifact_policy(df)
        cols = [c for c in self.active_features() if c in prepared.columns]
        feats = prepared[cols].astype(float)
        mask = feats.notna().all(axis=1).to_numpy()
        X = np.full((len(df), len(cols)), np.nan, dtype=float)
        if mask.any():
            raw = feats.loc[mask].to_numpy()
            if self._scaler is not None:
                raw = self._scaler.transform(raw)
            X[mask] = raw
        return X, mask, cols

    def assert_fit_excludes_well(self, held_out_well: str) -> None:
        if self._fit_wells is not None and held_out_well in self._fit_wells:
            raise AssertionError(
                f"LOWO leakage: held-out well {held_out_well} was in scaler fit wells {self._fit_wells}"
            )


def default_a1_features() -> List[str]:
    return list(a1_feature_sets()["A1_physical_compact"])
