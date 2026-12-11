"""
Linear + XGBoost stack with time-ordered expanding-window out-of-fold predictions.

Folds are cuts on unique training prediction dates. Each fold fits on all rows
strictly before the cut and predicts the next date block. Random KFold is not used.
The meta linear model sees only those out-of-fold predictions.
Validation and Test rows are never part of a fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


@dataclass
class LinearXGBConfig:
    seed: int = 0
    n_estimators: int = 200
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    n_folds: int = 4
    first_cut_fraction: float = 0.40
    architecture_name: str = "A1_LINEAR_XGB_STACK_v1"


@dataclass
class FoldBoundary:
    fold: int
    train_date_max: str
    pred_date_min: str
    pred_date_max: str
    n_train: int
    n_pred: int

    def to_dict(self) -> dict:
        return {
            "fold": self.fold,
            "train_date_max": self.train_date_max,
            "pred_date_min": self.pred_date_min,
            "pred_date_max": self.pred_date_max,
            "n_train": self.n_train,
            "n_pred": self.n_pred,
        }


class LinearXGBoostLinear:
    def __init__(self, config: LinearXGBConfig):
        self.config = config
        self.linear: Optional[LinearRegression] = None
        self.xgb: Optional[XGBRegressor] = None
        self.meta: Optional[LinearRegression] = None
        self.fold_boundaries: List[FoldBoundary] = []

    def _xgb(self) -> XGBRegressor:
        cfg = self.config
        return XGBRegressor(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            learning_rate=float(cfg.learning_rate),
            subsample=float(cfg.subsample),
            colsample_bytree=float(cfg.colsample_bytree),
            objective="reg:squarederror",
            random_state=int(cfg.seed),
            n_jobs=1,
        )

    def _date_cuts(self, unique_dates: np.ndarray) -> List[int]:
        n_folds = int(self.config.n_folds)
        if len(unique_dates) < n_folds + 2:
            raise RuntimeError("Not enough distinct train dates for expanding-window folds")
        start = float(self.config.first_cut_fraction)
        fracs = np.linspace(start, 1.0, n_folds + 1)
        cuts = []
        last = 1
        for frac in fracs:
            idx = int(np.floor(frac * len(unique_dates)))
            idx = min(max(idx, last), len(unique_dates))
            cuts.append(idx)
            last = idx + 1 if idx < len(unique_dates) else idx
        cuts[-1] = len(unique_dates)
        # Repair plateaus by spreading remaining dates.
        for i in range(1, len(cuts)):
            if cuts[i] <= cuts[i - 1]:
                cuts[i] = min(len(unique_dates), cuts[i - 1] + 1)
        cuts[-1] = len(unique_dates)
        if len(set(cuts)) != len(cuts):
            raise RuntimeError(f"Expanding-window cuts are not strictly increasing: {cuts}")
        return cuts

    def expanding_oof(
        self,
        x: np.ndarray,
        y: np.ndarray,
        dates: Sequence,
    ) -> tuple[np.ndarray, np.ndarray, List[FoldBoundary]]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        dates = pd.to_datetime(np.asarray(dates))
        order = np.argsort(dates.to_numpy(), kind="mergesort")
        unique = np.unique(dates.to_numpy())
        cuts = self._date_cuts(unique)
        oof_linear = np.full(len(y), np.nan)
        oof_xgb = np.full(len(y), np.nan)
        boundaries: List[FoldBoundary] = []
        for fold, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
            train_dates = set(unique[:left])
            pred_dates = set(unique[left:right])
            if not pred_dates:
                continue
            tr = np.array([d in train_dates for d in dates.to_numpy()])
            pr = np.array([d in pred_dates for d in dates.to_numpy()])
            if tr.sum() < 2 or pr.sum() < 1:
                raise RuntimeError(f"Fold {fold} is empty")
            if dates.to_numpy()[pr].min() <= dates.to_numpy()[tr].max():
                raise AssertionError("Expanding fold predicts a date that is not after its training block")
            lin = LinearRegression()
            lin.fit(x[tr], y[tr])
            tree = self._xgb()
            tree.fit(x[tr], y[tr])
            oof_linear[pr] = lin.predict(x[pr])
            oof_xgb[pr] = tree.predict(x[pr])
            boundaries.append(
                FoldBoundary(
                    fold=fold,
                    train_date_max=str(pd.Timestamp(unique[left - 1]).date()),
                    pred_date_min=str(pd.Timestamp(unique[left]).date()),
                    pred_date_max=str(pd.Timestamp(unique[right - 1]).date()),
                    n_train=int(tr.sum()),
                    n_pred=int(pr.sum()),
                )
            )
        if not np.isfinite(oof_linear).any():
            raise RuntimeError("Expanding-window OOF produced no predictions")
        return oof_linear, oof_xgb, boundaries

    def fit(self, x_train, y_train, dates, x_val=None, y_val=None) -> "LinearXGBoostLinear":
        del x_val, y_val
        x = np.asarray(x_train, dtype=float)
        y = np.asarray(y_train, dtype=float).ravel()
        oof_linear, oof_xgb, boundaries = self.expanding_oof(x, y, dates)
        self.fold_boundaries = boundaries
        usable = np.isfinite(oof_linear) & np.isfinite(oof_xgb)
        meta_x = np.column_stack([oof_linear[usable], oof_xgb[usable]])
        self.meta = LinearRegression()
        self.meta.fit(meta_x, y[usable])
        self.linear = LinearRegression()
        self.linear.fit(x, y)
        self.xgb = self._xgb()
        self.xgb.fit(x, y)
        return self

    def predict(self, x) -> np.ndarray:
        if self.linear is None or self.xgb is None or self.meta is None:
            raise RuntimeError("LinearXGBoostLinear must be fit before predict")
        x = np.asarray(x, dtype=float)
        stacked = np.column_stack([self.linear.predict(x), self.xgb.predict(x)])
        return np.asarray(self.meta.predict(stacked), dtype=float).ravel()

    def architecture_dict(self) -> dict:
        cfg = self.config
        return {
            "architecture_name": cfg.architecture_name,
            "framework": "sklearn+xgboost",
            "stacking": "expanding_window_oof_on_train_dates",
            "random_kfold": False,
            "n_folds": cfg.n_folds,
            "first_cut_fraction": cfg.first_cut_fraction,
            "uses_test_for_fit": False,
            "fold_boundaries": [b.to_dict() for b in self.fold_boundaries],
            "params": {
                "seed": cfg.seed,
                "n_estimators": cfg.n_estimators,
                "max_depth": cfg.max_depth,
                "learning_rate": cfg.learning_rate,
                "subsample": cfg.subsample,
                "colsample_bytree": cfg.colsample_bytree,
            },
        }
