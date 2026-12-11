"""
Leakage-free inputs for the paper model families. Task A1 (sensor-only VFM).

Window policy (locked before training):
    10 consecutive CALENDAR days of one well, every date present in the panel.
    Missing calendar days are not skipped. The candidate is dropped and logged.
    Shut-in and partial days that exist in the panel stay in the window with
    their real sensor values. is_shutin and is_partial are an explicit mask,
    not extra pixels, so t0_core remains the 8-sensor 3x3 arm.

Deltas (t2 only):
    delta_t = x_t - x_previous_observed_row of the same well.
    First row of a well: delta = 0.
    days_since_prev_row is the calendar gap to that previous row (0 at start).
    A restart after a hole keeps that raw difference. It is not divided by the
    gap and it does not use any future row.
    days_since_last_operating is calendar days since the last operating row
    of the same well (0 when this row is operating).

Targets:
    oil: y = BORE_OIL_VOL (Sm3/day). No target scaling, so the inverse is identity.
    residual (T1/T3): y = BORE_OIL_VOL - b_w, b_w = mean Train oil of well w.
    Inverse: y_hat_oil = y_hat_residual + b_w.
    Undefined if the well has no Train rows.

This is not Task B and it does not use the manuscript's oil lags.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.a1_sequences import (
    LOCKED_SPLIT_NAME,
    LOCKED_TRAIN_END,
    LOCKED_VAL_END,
    TARGET_COL,
    assert_a1_feature_allowlist,
    load_a1_panel,
)
from src.data.transforms import next_square, pad_feature_matrix
from src.features.physical_a1 import A1_BASE_SENSORS

EPS = 1.0
SEQ_LEN = 10
HOURS_LIMIT = 24.5

ENGINEERED = [
    "choke_opening_frac",
    "hours_frac",
    "P_bh_minus_whp",
    "P_whp_plus_dp_tubing",
    "P_recon_error",
    "temp_dh_minus_wh",
    "orifice_proxy",
    "whp_over_choke",
]

DELTA_SOURCES = [
    "AVG_WHP_P",
    "DP_CHOKE_SIZE",
    "AVG_CHOKE_SIZE_P",
    "AVG_DOWNHOLE_PRESSURE",
]
DELTA_NAMES = [f"d_{c}" for c in DELTA_SOURCES]
GAP_FEATURES = ["days_since_prev_row", "days_since_last_operating"]

ARM_FEATURES: Dict[str, List[str]] = {
    "t0_core": list(A1_BASE_SENSORS),
    "t0_eng": list(A1_BASE_SENSORS) + list(ENGINEERED),
    "t2_core": list(A1_BASE_SENSORS) + list(DELTA_NAMES) + list(GAP_FEATURES),
    "t2_eng": list(A1_BASE_SENSORS) + list(ENGINEERED) + list(DELTA_NAMES) + list(GAP_FEATURES),
}

TARGET_MODES = ("oil", "residual")
PRIMARY_ARM = "t0_core"
TASK_NAME = "A1_sensors_only_VFM"

DROP_NON_OPERATING = "non_operating_prediction_day"
DROP_HOURS = "hours_gt_24_5"
DROP_WARMUP = "warmup_insufficient_calendar_history"
DROP_GAP = "calendar_gap_in_window"
DROP_TARGET = "missing_target"


def arm_needs_engineered(arm: str) -> bool:
    return arm in ("t0_eng", "t2_eng")


def arm_needs_deltas(arm: str) -> bool:
    return arm in ("t2_core", "t2_eng")


def expected_side(arm: str) -> int:
    return int(np.sqrt(next_square(len(ARM_FEATURES[arm]))))


@dataclass
class ModelTensors:
    arm: str
    split: str
    target_mode: str
    cnn_images: np.ndarray
    sequence_images: np.ndarray
    sequence_vectors: np.ndarray
    tabular: np.ndarray
    context_flags: np.ndarray  # (N, T, 2) = is_shutin, is_partial
    y: np.ndarray
    y_oil: np.ndarray
    y_persist: np.ndarray  # oil on the previous calendar day; defined for every kept window
    wells: np.ndarray
    dates: np.ndarray
    window_has_shutin: np.ndarray
    feature_columns: List[str]
    side: int
    seq_len: int

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def content_hash(self) -> str:
        digest = hashlib.sha256()
        for name in (
            "cnn_images",
            "sequence_images",
            "sequence_vectors",
            "tabular",
            "context_flags",
            "y",
            "y_oil",
            "y_persist",
            "window_has_shutin",
        ):
            arr = np.ascontiguousarray(getattr(self, name))
            digest.update(name.encode())
            digest.update(arr.tobytes())
        digest.update(np.asarray(self.dates, dtype="datetime64[ns]").tobytes())
        digest.update("|".join(map(str, self.wells)).encode())
        digest.update("|".join(self.feature_columns).encode())
        return digest.hexdigest()


@dataclass
class FrozenImaging:
    arm: str
    feature_columns: List[str]
    arrangement: List[str]
    correlations: Dict[str, float]
    side: int
    scaler_mean: List[float]
    scaler_scale: List[float]
    train_medians: Dict[str, float]
    well_train_mean_oil: Dict[str, float]
    seq_len: int = SEQ_LEN
    target_col: str = TARGET_COL
    pad_value: float = 0.0
    split_name: str = LOCKED_SPLIT_NAME
    train_end: str = LOCKED_TRAIN_END
    val_end: str = LOCKED_VAL_END
    fit_row_policy: str = "train_operating_rows_only"
    window_policy: str = "10_consecutive_calendar_days_same_well"
    task: str = TASK_NAME
    _scaler: Optional[StandardScaler] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "task": self.task,
            "feature_columns": list(self.feature_columns),
            "arrangement": list(self.arrangement),
            "correlations_abs_train": dict(self.correlations),
            "n_features": len(self.feature_columns),
            "side": self.side,
            "image_shape": [self.side, self.side],
            "pad_value": self.pad_value,
            "seq_len": self.seq_len,
            "window_policy": self.window_policy,
            "context_flags": ["is_shutin", "is_partial"],
            "context_flags_are_pixels": False,
            "scaler_mean": list(self.scaler_mean),
            "scaler_scale": list(self.scaler_scale),
            "train_medians": dict(self.train_medians),
            "well_train_mean_oil": dict(self.well_train_mean_oil),
            "target_col": self.target_col,
            "target_inverse": "identity for oil; residual + well_train_mean_oil for residual",
            "split_name": self.split_name,
            "train_end": self.train_end,
            "val_end": self.val_end,
            "fit_row_policy": self.fit_row_policy,
            "adjacency": "artificial; not geological",
            "equivalent_to_manuscript_37_feature_setup": False,
            "oil_lags_removed": True,
            "excluded": [
                "calendar_as_feature",
                "cumulative_production",
                "oil_gas_water_volumes",
                "oil_lags",
                "well_one_hot",
            ],
        }


def _sensor_frame(df: pd.DataFrame, medians: Dict[str, float]) -> pd.DataFrame:
    out = df.sort_values(["WELL_BORE_CODE", "DATEPRD"]).copy()
    for c in A1_BASE_SENSORS:
        out[c] = out.groupby("WELL_BORE_CODE", sort=False)[c].ffill()
        out[c] = out[c].fillna(float(medians[c]))
    return out


def _add_engineered(out: pd.DataFrame) -> pd.DataFrame:
    choke = out["AVG_CHOKE_SIZE_P"].astype(float)
    hours = out["ON_STREAM_HRS"].astype(float)
    whp = out["AVG_WHP_P"].astype(float)
    dp_tub = out["AVG_DP_TUBING"].astype(float)
    pbh = out["AVG_DOWNHOLE_PRESSURE"].astype(float)
    tbh = out["AVG_DOWNHOLE_TEMPERATURE"].astype(float)
    wht = out["AVG_WHT_P"].astype(float)
    dp_choke = out["DP_CHOKE_SIZE"].astype(float)
    opening = choke / 100.0
    out["choke_opening_frac"] = opening
    out["hours_frac"] = hours / 24.0
    out["P_bh_minus_whp"] = pbh - whp
    out["P_whp_plus_dp_tubing"] = whp + dp_tub
    out["P_recon_error"] = pbh - (whp + dp_tub)
    out["temp_dh_minus_wh"] = tbh - wht
    out["orifice_proxy"] = opening * np.sqrt(np.clip(dp_choke.to_numpy(), 0.0, None))
    out["whp_over_choke"] = whp / (choke + EPS)
    return out


def _add_deltas(out: pd.DataFrame) -> pd.DataFrame:
    """Deltas versus the previous observed row. Gaps stay visible; nothing is imputed across them."""
    pieces = []
    grouped = out.groupby("WELL_BORE_CODE", sort=False)
    for _, g in grouped:
        g = g.copy()
        dates = pd.to_datetime(g["DATEPRD"])
        if dates.duplicated().any():
            raise AssertionError(f"Duplicate dates in well {g['WELL_BORE_CODE'].iloc[0]}")
        if not dates.is_monotonic_increasing:
            raise AssertionError("Well rows must be chronological")
        gap = (dates - dates.shift(1)).dt.days
        g["days_since_prev_row"] = gap.fillna(0.0).astype(float)
        for src, name in zip(DELTA_SOURCES, DELTA_NAMES):
            g[name] = g[src].astype(float).diff().fillna(0.0)
        operating = (
            g["is_operating"].map(as_bool).to_numpy(dtype=bool)
            if "is_operating" in g.columns
            else np.ones(len(g), dtype=bool)
        )
        since = np.zeros(len(g), dtype=float)
        last_op = None
        first = dates.iloc[0]
        for i, (dt, is_op) in enumerate(zip(dates, operating)):
            if is_op:
                since[i] = 0.0
                last_op = dt
            elif last_op is None:
                since[i] = float((dt - first).days)
            else:
                since[i] = float((dt - last_op).days)
        g["days_since_last_operating"] = since
        pieces.append(g)
    return pd.concat(pieces, axis=0)


def materialize_features(df: pd.DataFrame, arm: str, medians: Dict[str, float]) -> pd.DataFrame:
    if arm not in ARM_FEATURES:
        raise KeyError(f"Unknown arm {arm!r}. Choose from {sorted(ARM_FEATURES)}")
    out = _sensor_frame(df, medians)
    if arm_needs_engineered(arm) or arm_needs_deltas(arm):
        # Engineered columns are needed for t0_eng and t2_eng. Deltas need the raw sensors only,
        # but computing engineered on t2_core is harmless and unused.
        if arm_needs_engineered(arm):
            out = _add_engineered(out)
    if arm_needs_deltas(arm):
        out = _add_deltas(out)
    cols = ARM_FEATURES[arm]
    assert_a1_feature_allowlist(cols)
    if out[cols].isna().any().any():
        raise RuntimeError(f"NaNs remain in features for arm {arm}")
    return out


def _fit_rows(df: pd.DataFrame) -> pd.DataFrame:
    train = df[df["split"].astype(str) == "train"].copy()
    if train.empty:
        raise RuntimeError("No train rows")
    if "is_operating" in train.columns:
        operating = train[train["is_operating"] == True]  # noqa: E712
        if len(operating):
            return operating
    return train


def _arrangement(train_raw: pd.DataFrame, columns: Sequence[str], target_col: str) -> Tuple[List[str], Dict[str, float]]:
    y = train_raw[target_col].astype(float)
    scored = []
    for c in columns:
        corr = train_raw[c].astype(float).corr(y)
        value = 0.0 if pd.isna(corr) else abs(float(corr))
        scored.append((c, value))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [c for c, _ in scored], {c: v for c, v in scored}


def fit_imaging(df: pd.DataFrame, arm: str, target_col: str = TARGET_COL) -> FrozenImaging:
    if target_col != TARGET_COL:
        raise AssertionError("Primary target is BORE_OIL_VOL")
    columns = ARM_FEATURES[arm]
    assert_a1_feature_allowlist(columns)
    fit_src = _fit_rows(df)
    medians = {c: float(fit_src[c].astype(float).median(skipna=True)) for c in A1_BASE_SENSORS}
    featured = materialize_features(df, arm, medians)
    train_raw = featured.loc[_fit_rows(featured).index]
    scaler = StandardScaler()
    scaler.fit(train_raw[columns].astype(float))
    order, corrs = _arrangement(train_raw, columns, target_col)
    oil = featured[featured["split"].astype(str) == "train"]
    means = oil.groupby("WELL_BORE_CODE")[target_col].mean().astype(float).to_dict()
    side = int(np.sqrt(next_square(len(columns))))
    return FrozenImaging(
        arm=arm,
        feature_columns=list(columns),
        arrangement=order,
        correlations=corrs,
        side=side,
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        train_medians=medians,
        well_train_mean_oil={str(k): float(v) for k, v in means.items()},
        _scaler=scaler,
    )


def _scaler_of(spec: FrozenImaging) -> StandardScaler:
    if spec._scaler is not None:
        return spec._scaler
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(spec.scaler_mean, dtype=float)
    scaler.scale_ = np.asarray(spec.scaler_scale, dtype=float)
    scaler.n_features_in_ = len(spec.feature_columns)
    scaler.var_ = scaler.scale_ ** 2
    spec._scaler = scaler
    return scaler


def scale_frame(df: pd.DataFrame, spec: FrozenImaging) -> pd.DataFrame:
    featured = materialize_features(df, spec.arm, spec.train_medians)
    scaled = featured.copy()
    values = _scaler_of(spec).transform(featured[spec.feature_columns].astype(float))
    scaled[spec.feature_columns] = values
    return scaled


def as_bool(value, default: bool = True) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes"}
    return bool(value)


def _drop_reason(row: pd.Series) -> Optional[str]:
    operating = as_bool(row["is_operating"]) if "is_operating" in row.index else True
    if not operating:
        return DROP_NON_OPERATING
    hours = float(row["ON_STREAM_HRS"]) if "ON_STREAM_HRS" in row.index else 0.0
    if hours > HOURS_LIMIT:
        return DROP_HOURS
    if pd.isna(row.get("BORE_OIL_VOL", np.nan)):
        return DROP_TARGET
    return None


def _calendar_index_map(dates: pd.Series) -> Dict[pd.Timestamp, int]:
    mapping = {}
    for i, raw in enumerate(dates):
        key = pd.Timestamp(raw)
        if key in mapping:
            raise AssertionError(f"Duplicate panel date {key}")
        mapping[key] = i
    return mapping


def classify_window(
    dates: pd.Series,
    end: int,
    seq_len: int,
    mapping: Optional[Dict[pd.Timestamp, int]] = None,
) -> Tuple[Optional[List[int]], Optional[str]]:
    """Return row positions of a complete calendar window, or a drop reason."""
    pred = pd.Timestamp(dates.iloc[end])
    first = pd.Timestamp(dates.iloc[0])
    needed = [pred - pd.Timedelta(days=seq_len - 1 - k) for k in range(seq_len)]
    if mapping is None:
        mapping = _calendar_index_map(dates)
    missing = [d for d in needed if d not in mapping]
    if not missing:
        return [mapping[d] for d in needed], None
    if all(d < first for d in missing):
        return None, DROP_WARMUP
    return None, DROP_GAP


def iter_sample_decisions(scaled: pd.DataFrame, seq_len: int) -> List[dict]:
    """One decision per panel row. Kept samples carry the window; drops carry a reason."""
    decisions = []
    for _, g in scaled.groupby("WELL_BORE_CODE", sort=True):
        g = g.sort_values("DATEPRD").reset_index(drop=True)
        dates = pd.to_datetime(g["DATEPRD"])
        if not dates.is_monotonic_increasing:
            raise AssertionError("Well rows must be chronological")
        mapping = _calendar_index_map(dates)
        for end in range(len(g)):
            row = g.iloc[end]
            reason = _drop_reason(row)
            positions = None
            if reason is None:
                positions, reason = classify_window(dates, end, seq_len, mapping)
            window = g.iloc[positions] if positions is not None else None
            if window is not None:
                if window["WELL_BORE_CODE"].nunique() != 1:
                    raise AssertionError("Window crossed wells")
                if (pd.to_datetime(window["DATEPRD"]) > pd.Timestamp(row["DATEPRD"])).any():
                    raise AssertionError("Future date inside a window")
                span = (pd.Timestamp(window["DATEPRD"].iloc[-1]) - pd.Timestamp(window["DATEPRD"].iloc[0])).days
                if span != seq_len - 1 or len(window) != seq_len:
                    raise AssertionError("Window is not 10 consecutive calendar days")
            decisions.append(
                {
                    "well": row["WELL_BORE_CODE"],
                    "date": pd.Timestamp(row["DATEPRD"]),
                    "split": str(row["split"]),
                    "reason": reason,
                    "window": window,
                    "pred": row,
                }
            )
    return decisions


def _targets(pred: pd.Series, spec: FrozenImaging, mode: str) -> Tuple[float, float]:
    oil = float(pred[spec.target_col])
    if mode == "oil":
        return oil, oil
    if mode != "residual":
        raise KeyError(mode)
    well = str(pred["WELL_BORE_CODE"])
    if well not in spec.well_train_mean_oil:
        raise KeyError(f"Residual target is undefined for well {well}: it has no Train oil mean")
    return oil - spec.well_train_mean_oil[well], oil


def _empty_tensors(spec: FrozenImaging, split: str, target_mode: str) -> ModelTensors:
    f = len(spec.arrangement)
    h = spec.side
    t = spec.seq_len
    return ModelTensors(
        arm=spec.arm,
        split=split,
        target_mode=target_mode,
        cnn_images=np.zeros((0, 1, h, h), dtype=np.float64),
        sequence_images=np.zeros((0, t, 1, h, h), dtype=np.float64),
        sequence_vectors=np.zeros((0, t, f), dtype=np.float64),
        tabular=np.zeros((0, f), dtype=np.float64),
        context_flags=np.zeros((0, t, 2), dtype=np.float64),
        y=np.zeros((0,), dtype=np.float64),
        y_oil=np.zeros((0,), dtype=np.float64),
        y_persist=np.zeros((0,), dtype=np.float64),
        wells=np.array([], dtype=object),
        dates=np.array([], dtype="datetime64[ns]"),
        window_has_shutin=np.zeros((0,), dtype=bool),
        feature_columns=list(spec.arrangement),
        side=h,
        seq_len=t,
    )


def build_tensors(
    df: pd.DataFrame,
    spec: FrozenImaging,
    split: str,
    target_mode: str = "oil",
    include_targets: bool = True,
) -> ModelTensors:
    """Build samples for one split.

    Eligibility (hours, operating flag, calendar window) is decided on the
    unscaled frame. Scaling happens after that, so a scaled hour cannot hide
    a raw hour above 24.5.
    """
    if target_mode not in TARGET_MODES:
        raise KeyError(target_mode)
    raw = materialize_features(df, spec.arm, spec.train_medians)
    kept_decisions = [
        d for d in iter_sample_decisions(raw, spec.seq_len) if d["split"] == split and d["reason"] is None
    ]
    scaled = raw.copy()
    scaled[spec.feature_columns] = _scaler_of(spec).transform(raw[spec.feature_columns].astype(float))
    scaled["DATEPRD"] = pd.to_datetime(scaled["DATEPRD"])
    scaled = scaled.set_index(["WELL_BORE_CODE", "DATEPRD"], drop=False)
    kept = []
    for decision in kept_decisions:
        keys = [
            (row.WELL_BORE_CODE, pd.Timestamp(row.DATEPRD))
            for row in decision["window"].itertuples(index=False)
        ]
        window = scaled.loc[keys].reset_index(drop=True)
        pred = window.iloc[-1]
        kept.append({**decision, "window": window, "pred": pred})
    if not kept:
        return _empty_tensors(spec, split, target_mode)

    seq_images = []
    seq_vectors = []
    flags = []
    y = []
    y_oil = []
    y_persist = []
    wells = []
    dates = []
    has_shut = []
    for sample in kept:
        window = sample["window"]
        ordered = window[spec.arrangement].astype(float).to_numpy()
        frames = pad_feature_matrix(ordered, spec.side)[:, None, :, :]
        shut = window["is_shutin"].astype(float).to_numpy() if "is_shutin" in window.columns else np.zeros(len(window))
        partial = window["is_partial"].astype(float).to_numpy() if "is_partial" in window.columns else np.zeros(len(window))
        seq_images.append(frames)
        seq_vectors.append(ordered)
        flags.append(np.stack([shut, partial], axis=1))
        if include_targets:
            target, oil = _targets(sample["pred"], spec, target_mode)
            y.append(target)
            y_oil.append(oil)
            y_persist.append(float(window[spec.target_col].iloc[-2]))
        else:
            y.append(np.nan)
            y_oil.append(np.nan)
            y_persist.append(np.nan)
        wells.append(sample["pred"]["WELL_BORE_CODE"])
        dates.append(np.datetime64(pd.Timestamp(sample["pred"]["DATEPRD"])))
        has_shut.append(bool(np.any(shut > 0)))

    sequence_images = np.stack(seq_images, axis=0)
    sequence_vectors = np.stack(seq_vectors, axis=0)
    return ModelTensors(
        arm=spec.arm,
        split=split,
        target_mode=target_mode,
        cnn_images=sequence_images[:, -1, :, :, :],
        sequence_images=sequence_images,
        sequence_vectors=sequence_vectors,
        tabular=sequence_vectors[:, -1, :],
        context_flags=np.stack(flags, axis=0),
        y=np.asarray(y, dtype=np.float64),
        y_oil=np.asarray(y_oil, dtype=np.float64),
        y_persist=np.asarray(y_persist, dtype=np.float64),
        wells=np.asarray(wells, dtype=object),
        dates=np.asarray(dates),
        window_has_shutin=np.asarray(has_shut, dtype=bool),
        feature_columns=list(spec.arrangement),
        side=spec.side,
        seq_len=spec.seq_len,
    )


def reconciliation_tables(df: pd.DataFrame, seq_len: int = SEQ_LEN) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Row accounting, dropped-row log, and kept-sample shut-in fractions.

    The drop log has no targets. Test sample counts are rows with reason None.
    """
    # Decisions do not need scaled features. Use the panel itself.
    work = df.sort_values(["WELL_BORE_CODE", "DATEPRD"]).copy()
    decisions = iter_sample_decisions(work, seq_len)
    log_rows = []
    for d in decisions:
        if d["reason"] is None:
            continue
        log_rows.append(
            {
                "WELL_BORE_CODE": d["well"],
                "DATEPRD": pd.Timestamp(d["date"]).strftime("%Y-%m-%d"),
                "split": d["split"],
                "reason": d["reason"],
            }
        )
    drops = pd.DataFrame(log_rows, columns=["WELL_BORE_CODE", "DATEPRD", "split", "reason"])

    records = []
    fraction_rows = []
    for (well, split), g in work.groupby(["WELL_BORE_CODE", "split"], sort=True):
        n_rows = int(len(g))
        subset = [d for d in decisions if d["well"] == well and d["split"] == split]
        def n_reason(reason: str) -> int:
            return sum(1 for d in subset if d["reason"] == reason)

        kept = [d for d in subset if d["reason"] is None]
        records.append(
            {
                "WELL_BORE_CODE": well,
                "split": split,
                "n_rows": n_rows,
                "minus_non_operating": n_reason(DROP_NON_OPERATING),
                "minus_hours_gt_24_5": n_reason(DROP_HOURS),
                "minus_warmup": n_reason(DROP_WARMUP),
                "minus_calendar_gap": n_reason(DROP_GAP),
                "minus_windows_containing_shutin": 0,
                "minus_missing_target": n_reason(DROP_TARGET),
                "n_samples": len(kept),
            }
        )
    recon = pd.DataFrame(records)
    for split, g in work.groupby("split", sort=True):
        kept = [d for d in decisions if d["split"] == split and d["reason"] is None]
        if not kept:
            frac = float("nan")
            n_kept = 0
        else:
            flags = []
            for d in kept:
                shut = d["window"]["is_shutin"].astype(bool).to_numpy() if "is_shutin" in d["window"].columns else np.zeros(len(d["window"]), dtype=bool)
                flags.append(bool(shut.any()))
            frac = float(np.mean(flags))
            n_kept = len(kept)
        fraction_rows.append({"split": split, "n_samples": n_kept, "fraction_window_contains_shutin": frac})
    # Pooled rows too
    pooled = (
        recon.groupby("split", sort=True)[
            [
                "n_rows",
                "minus_non_operating",
                "minus_hours_gt_24_5",
                "minus_warmup",
                "minus_calendar_gap",
                "minus_windows_containing_shutin",
                "minus_missing_target",
                "n_samples",
            ]
        ]
        .sum()
        .reset_index()
    )
    pooled.insert(0, "WELL_BORE_CODE", "ALL")
    recon = pd.concat([recon, pooled], ignore_index=True)
    fractions = pd.DataFrame(fraction_rows)
    return recon, drops, fractions


def load_panel_for_models(processed_csv: str = "data/processed/daily_with_split.csv") -> pd.DataFrame:
    return load_a1_panel(processed_csv)
