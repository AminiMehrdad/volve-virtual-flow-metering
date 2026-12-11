"""
Leakage-safe Task A1 sequence dataset (physical sensors only).

Variant: consecutive observed daily rows within each well (length L).
Target = BORE_OIL_VOL on the final day of each window.
Same-day sensors on the prediction day are allowed (VFM).
Forbidden: oil/gas/water volumes as features; future rows; cross-well windows.
Test prediction days are excluded from builders used by the smoke/train path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.splits_global import assign_global_split
from src.features.physical_a1 import A1_BASE_SENSORS, assert_no_forbidden_columns
from src.utils.io import load_yaml, resolve_path

LOCKED_SPLIT_NAME = "C_73_9_18"
LOCKED_TRAIN_END = "2015-03-31"
LOCKED_VAL_END = "2015-08-31"
TARGET_COL = "BORE_OIL_VOL"
TARGET_UNITS = "Sm3_per_day_volume"

FORBIDDEN_SUBSTRINGS = (
    "BORE_OIL",
    "BORE_GAS",
    "BORE_WAT",
    "oil_gas",
    "GOR",
)


@dataclass
class A1SequenceSpec:
    feature_cols: List[str] = field(default_factory=lambda: list(A1_BASE_SENSORS))
    seq_len: int = 10
    target_col: str = TARGET_COL
    require_operating_target: bool = True
    splits_allowed: Tuple[str, ...] = ("train", "val")  # never "test" for this path


@dataclass
class A1SequenceBatch:
    """Numpy arrays ready for torch conversion."""

    X: np.ndarray  # (N, T, F)
    y: np.ndarray  # (N,)
    wells: np.ndarray
    dates: np.ndarray  # prediction dates
    splits: np.ndarray
    feature_cols: List[str]
    seq_len: int
    target_col: str
    target_units: str = TARGET_UNITS

    def __len__(self) -> int:
        return int(self.X.shape[0])


@dataclass
class A1SequencePreprocessor:
    """Train-only impute + scale for A1 sensor features."""

    feature_cols: List[str]
    scaler: Optional[StandardScaler] = None
    train_medians: Dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    def fit(self, df_train: pd.DataFrame) -> "A1SequencePreprocessor":
        assert_a1_feature_allowlist(self.feature_cols)
        work = df_train.sort_values(["WELL_BORE_CODE", "DATEPRD"]).copy()
        for c in self.feature_cols:
            self.train_medians[c] = float(work[c].astype(float).median(skipna=True))
        work = self._impute(work)
        x = work[self.feature_cols].astype(float)
        self.scaler = StandardScaler()
        self.scaler.fit(x)
        self.fitted = True
        return self

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["WELL_BORE_CODE", "DATEPRD"]).copy()
        for c in self.feature_cols:
            out[c] = out.groupby("WELL_BORE_CODE")[c].ffill()
            out[c] = out[c].fillna(self.train_medians[c])
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted or self.scaler is None:
            raise RuntimeError("A1SequencePreprocessor must be fit on train before transform")
        out = self._impute(df)
        vals = self.scaler.transform(out[self.feature_cols].astype(float))
        out[self.feature_cols] = vals
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "feature_cols": list(self.feature_cols),
            "train_medians": dict(self.train_medians),
            "scaler_mean": None if self.scaler is None else self.scaler.mean_.tolist(),
            "scaler_scale": None if self.scaler is None else self.scaler.scale_.tolist(),
            "fitted": self.fitted,
        }


def assert_a1_feature_allowlist(cols: Sequence[str]) -> None:
    assert_no_forbidden_columns(list(cols))
    for c in cols:
        up = c.upper()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in up:
                raise AssertionError(f"Forbidden A1 feature pattern {bad!r} in {c!r}")
        if c.startswith("well_") or c == "WELL_BORE_CODE":
            raise AssertionError(f"Well identity feature forbidden: {c}")


def load_locked_split_config(path: str = "configs/splits.yaml") -> Dict[str, Any]:
    cfg = load_yaml(path)
    if cfg.get("chosen") != LOCKED_SPLIT_NAME:
        raise AssertionError(
            f"Refusing to proceed: splits.yaml chosen={cfg.get('chosen')!r} "
            f"!= locked {LOCKED_SPLIT_NAME!r}"
        )
    cut = cfg["chosen_cutoffs"]
    if cut["train_end"] != LOCKED_TRAIN_END or cut["val_end"] != LOCKED_VAL_END:
        raise AssertionError("Locked C_73_9_18 cutoffs mismatch in configs/splits.yaml")
    return cfg


def load_a1_panel(
    processed_csv: str = "data/processed/daily_with_split.csv",
    splits_yaml: str = "configs/splits.yaml",
    allow_test_rows_in_frame: bool = True,
) -> pd.DataFrame:
    """
    Load panel and enforce authoritative C_73_9_18 labels.

    Rows with split==test may remain in the frame for integrity checks, but sequence
    builders for training must exclude test prediction days.
    """
    load_locked_split_config(splits_yaml)
    path = resolve_path(processed_csv)
    if path.name == "daily_processed.csv":
        raise AssertionError(
            "A1 deep path requires daily_with_split.csv (authoritative split labels). "
            "Do not use daily_processed.csv alone."
        )
    legacy = resolve_path("data/processed").joinpath("split_bounds.json")
    if legacy.exists():
        raise AssertionError(
            "Found deprecated data/processed/split_bounds.json. "
            "Use split_applied.json / daily_with_split.csv / configs/splits.yaml only. "
            "Expected renamed artifact: split_bounds.STALE_per_well_ratios.json"
        )

    df = pd.read_csv(path, parse_dates=["DATEPRD"])
    if "split" not in df.columns:
        raise AssertionError("Input missing locked split column")

    expected = assign_global_split(
        df[["DATEPRD"]].assign(WELL_BORE_CODE=df["WELL_BORE_CODE"]),
        LOCKED_TRAIN_END,
        LOCKED_VAL_END,
    )["split"].astype(str)
    if not (df["split"].astype(str).values == expected.values).all():
        raise AssertionError("Panel split labels do not match locked C_73_9_18 cutoffs")

    if not allow_test_rows_in_frame:
        df = df[df["split"] != "test"].copy()
    return df.sort_values(["WELL_BORE_CODE", "DATEPRD"]).reset_index(drop=True)


def _valid_target_mask(row: pd.Series, spec: A1SequenceSpec) -> bool:
    if pd.isna(row[spec.target_col]):
        return False
    if spec.require_operating_target and not bool(row.get("is_operating", True)):
        return False
    return True


def build_sequences_for_well(
    well_df: pd.DataFrame,
    spec: A1SequenceSpec,
) -> List[dict]:
    """
    Build consecutive-row windows for a single well (already sorted).
    Does not cross wells. Skips windows with insufficient history.
    """
    if well_df["WELL_BORE_CODE"].nunique() != 1:
        raise AssertionError("build_sequences_for_well requires a single well")
    # Require caller / groupby output to already be chronological (no silent reordering).
    if not well_df["DATEPRD"].is_monotonic_increasing:
        raise AssertionError("Well rows must be chronological")
    g = well_df.reset_index(drop=True)

    samples: List[dict] = []
    L = spec.seq_len
    if len(g) < L:
        return samples

    feat = list(spec.feature_cols)
    assert_a1_feature_allowlist(feat)

    for end in range(L - 1, len(g)):
        start = end - L + 1
        window = g.iloc[start : end + 1]
        pred = g.iloc[end]
        # temporal safety: all window dates <= prediction date
        if window["DATEPRD"].iloc[-1] != pred["DATEPRD"]:
            raise AssertionError("Window must end on prediction row")
        if (window["DATEPRD"] > pred["DATEPRD"]).any():
            raise AssertionError("Future information in window")
        # consecutive indices in the well panel (observed-row sequence)
        if window.index.tolist() != list(range(start, end + 1)):
            raise AssertionError("Non-contiguous window indices")

        split = str(pred["split"])
        if split not in spec.splits_allowed:
            continue
        if not _valid_target_mask(pred, spec):
            continue
        if window[feat].isna().any().any():
            continue

        x = window[feat].astype(float).to_numpy()
        y = float(pred[spec.target_col])
        samples.append(
            {
                "X": x,
                "y": y,
                "well": pred["WELL_BORE_CODE"],
                "date": pd.Timestamp(pred["DATEPRD"]),
                "split": split,
                "window_dates": [pd.Timestamp(d) for d in window["DATEPRD"].tolist()],
            }
        )
    return samples


def build_a1_sequence_batch(
    df: pd.DataFrame,
    spec: A1SequenceSpec,
    preprocessor: Optional[A1SequencePreprocessor] = None,
) -> A1SequenceBatch:
    """Build pooled batch; optional transform must already be fit on train."""
    assert_a1_feature_allowlist(spec.feature_cols)
    if "test" in spec.splits_allowed:
        raise AssertionError("A1 deep training path must not include test in splits_allowed")

    panel = df.copy()
    if preprocessor is not None:
        panel = preprocessor.transform(panel)

    samples: List[dict] = []
    for _, g in panel.groupby("WELL_BORE_CODE", sort=True):
        g = g.sort_values("DATEPRD")
        samples.extend(build_sequences_for_well(g, spec))

    if not samples:
        return A1SequenceBatch(
            X=np.zeros((0, spec.seq_len, len(spec.feature_cols)), dtype=np.float64),
            y=np.zeros((0,), dtype=np.float64),
            wells=np.array([], dtype=object),
            dates=np.array([], dtype="datetime64[ns]"),
            splits=np.array([], dtype=object),
            feature_cols=list(spec.feature_cols),
            seq_len=spec.seq_len,
            target_col=spec.target_col,
        )

    X = np.stack([s["X"] for s in samples], axis=0)
    y = np.asarray([s["y"] for s in samples], dtype=np.float64)
    wells = np.asarray([s["well"] for s in samples], dtype=object)
    dates = np.asarray([np.datetime64(s["date"]) for s in samples])
    splits = np.asarray([s["split"] for s in samples], dtype=object)
    return A1SequenceBatch(
        X=X,
        y=y,
        wells=wells,
        dates=dates,
        splits=splits,
        feature_cols=list(spec.feature_cols),
        seq_len=spec.seq_len,
        target_col=spec.target_col,
    )


def fit_preprocessor_on_train(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> A1SequencePreprocessor:
    """Fit impute+scaler on train rows only (operating preferred for medians/scale)."""
    assert_a1_feature_allowlist(feature_cols)
    train = df[df["split"] == "train"].copy()
    if "is_operating" in train.columns:
        op = train[train["is_operating"] == True]  # noqa: E712
        if len(op):
            train = op
    if train.empty:
        raise RuntimeError("No train rows to fit A1 preprocessor")
    prep = A1SequencePreprocessor(feature_cols=list(feature_cols))
    return prep.fit(train)


def split_batch(batch: A1SequenceBatch, split: str) -> A1SequenceBatch:
    mask = batch.splits == split
    return A1SequenceBatch(
        X=batch.X[mask],
        y=batch.y[mask],
        wells=batch.wells[mask],
        dates=batch.dates[mask],
        splits=batch.splits[mask],
        feature_cols=batch.feature_cols,
        seq_len=batch.seq_len,
        target_col=batch.target_col,
    )


def sequence_layout_dict(spec: A1SequenceSpec) -> Dict[str, Any]:
    return {
        "variant": "consecutive_observed_rows_per_well",
        "seq_len": spec.seq_len,
        "predict_offset": 0,
        "target_is_final_day_of_window": True,
        "target_col": spec.target_col,
        "target_units": TARGET_UNITS,
        "feature_cols": list(spec.feature_cols),
        "same_day_sensors_on_prediction_day_allowed": True,
        "cross_well_sequences_forbidden": True,
        "calendar_gap_filling": False,
        "splits_allowed": list(spec.splits_allowed),
        "locked_split": LOCKED_SPLIT_NAME,
        "train_end": LOCKED_TRAIN_END,
        "val_end": LOCKED_VAL_END,
        "validation_may_use_train_period_history": True,
        "note": (
            "History rows dated in the train period may appear inside a val window "
            "when prediction day is in val; this is causal context, not leakage."
        ),
    }
