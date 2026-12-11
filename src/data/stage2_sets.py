"""Q1 information sets. Same calendar windows as Stage 1b.

`prepare_set` still returns train and validation only. `prepare_evaluation` also
builds the locked test split so it can be scored after a model is already chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.model_images import (
    HOURS_LIMIT,
    SEQ_LEN,
    _sensor_frame,
    as_bool,
    classify_window,
    iter_sample_decisions,
)
from src.data.transforms import next_square, pad_feature_matrix
from src.features.physical_a1 import A1_BASE_SENSORS

SENSORS = list(A1_BASE_SENSORS)
SET_CHANNELS = {
    "A0": SENSORS + ["BORE_GAS_VOL", "BORE_WAT_VOL"],
    "A1": list(SENSORS),
    "A2": list(SENSORS),
    "P": SENSORS + ["BORE_GAS_VOL", "BORE_WAT_VOL"],
    "B": SENSORS + ["BORE_GAS_VOL", "BORE_WAT_VOL", "BORE_OIL_VOL"],
}
SET_HAS_LAGS = {"A0": False, "A1": False, "A2": True, "P": True, "B": False}
N_LAGS = 10


@dataclass
class SetBatch:
    name: str
    split: str
    daily: np.ndarray
    flags: np.ndarray
    lags: np.ndarray
    images: np.ndarray
    y: np.ndarray
    wells: np.ndarray
    dates: np.ndarray
    window_end: np.ndarray
    side: int
    channels: List[str]
    target_name: str

    def __len__(self) -> int:
        return int(self.y.shape[0])


def design_matrix(batch: SetBatch) -> np.ndarray:
    parts = [batch.daily.reshape(len(batch), -1), batch.flags.reshape(len(batch), -1)]
    if batch.lags.shape[1]:
        parts.append(batch.lags)
    return np.concatenate(parts, axis=1).astype(np.float64)


def _operating_mask(frame: pd.DataFrame) -> pd.Series:
    if "is_operating" not in frame.columns:
        return pd.Series(True, index=frame.index)
    return frame["is_operating"].map(lambda v: as_bool(v, default=False))


def _fit_rows(frame: pd.DataFrame) -> pd.DataFrame:
    train = frame.loc[frame["split"].astype(str) == "train"]
    operating = train.loc[_operating_mask(train)]
    return operating if len(operating) else train


def _fill_sensors(panel: pd.DataFrame) -> pd.DataFrame:
    fit = _fit_rows(panel)
    medians = {c: float(fit[c].astype(float).median(skipna=True)) for c in SENSORS}
    out = _sensor_frame(panel, medians)
    fit_idx = _fit_rows(out).index
    water_median = float(out.loc[fit_idx, "BORE_WAT_VOL"].astype(float).median(skipna=True))
    out["BORE_WAT_VOL"] = out.groupby("WELL_BORE_CODE", sort=False)["BORE_WAT_VOL"].ffill()
    out["BORE_WAT_VOL"] = out["BORE_WAT_VOL"].fillna(water_median)
    return out


def _arrangement(train_raw: pd.DataFrame, columns: Sequence[str], target: str) -> List[str]:
    y = train_raw[target].astype(float)
    scored = []
    for col in columns:
        corr = train_raw[col].astype(float).corr(y)
        scored.append((col, 0.0 if pd.isna(corr) else abs(float(corr))))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [col for col, _ in scored]


def _scale(train_values: np.ndarray, *others: np.ndarray) -> Tuple[np.ndarray, ...]:
    scaler = StandardScaler().fit(train_values)
    scale = np.asarray(scaler.scale_, dtype=float).copy()
    scale[scale == 0.0] = 1.0
    scaler.scale_ = scale

    def apply(values: np.ndarray) -> np.ndarray:
        flat = values.reshape(-1, values.shape[-1])
        scaled = scaler.transform(flat).reshape(values.shape)
        return scaled.astype(np.float64)

    return tuple(apply(block) for block in (train_values, *others))


def _oil_lookup(panel: pd.DataFrame) -> Dict[Tuple[str, pd.Timestamp], float]:
    lookup = {}
    for row in panel.itertuples(index=False):
        lookup[(str(row.WELL_BORE_CODE), pd.Timestamp(row.DATEPRD).normalize())] = float(row.BORE_OIL_VOL)
    return lookup


def _lag_matrix(wells, dates, lookup) -> np.ndarray:
    out = np.empty((len(wells), N_LAGS), dtype=np.float64)
    for i, (well, day) in enumerate(zip(wells, dates)):
        stamp = pd.Timestamp(day).normalize()
        for k in range(1, N_LAGS + 1):
            out[i, k - 1] = lookup.get((str(well), stamp - pd.Timedelta(days=k)), np.nan)
    return out


def _flags(window: pd.DataFrame) -> np.ndarray:
    shut = window["is_shutin"].map(lambda v: float(as_bool(v, default=False))).to_numpy()
    partial = window["is_partial"].map(lambda v: float(as_bool(v, default=False))).to_numpy()
    return np.stack([shut, partial], axis=1)


def _pack(name, split, daily, flags, lags, y, wells, dates, window_end, channels, target_name) -> SetBatch:
    side = int(np.sqrt(next_square(len(channels))))
    if len(y) == 0:
        empty_daily = np.zeros((0, SEQ_LEN, len(channels)))
        return SetBatch(
            name, split, empty_daily, np.zeros((0, SEQ_LEN, 2)),
            np.zeros((0, N_LAGS if SET_HAS_LAGS[name] else 0)),
            np.zeros((0, SEQ_LEN, 1, side, side)),
            np.zeros((0,)), np.array([], dtype=object),
            np.array([], dtype="datetime64[ns]"), np.array([], dtype="datetime64[ns]"),
            side, list(channels), target_name,
        )
    frames = np.stack([pad_feature_matrix(day, side)[:, None, :, :] for day in daily], axis=0)
    return SetBatch(
        name=name,
        split=split,
        daily=np.asarray(daily, dtype=np.float64),
        flags=np.asarray(flags, dtype=np.float64),
        lags=np.asarray(lags, dtype=np.float64),
        images=frames.astype(np.float64),
        y=np.asarray(y, dtype=np.float64),
        wells=np.asarray(wells, dtype=object),
        dates=np.asarray(dates, dtype="datetime64[ns]"),
        window_end=np.asarray(window_end, dtype="datetime64[ns]"),
        side=side,
        channels=list(channels),
        target_name=target_name,
    )


def _empty_bucket() -> dict:
    return {"daily": [], "flags": [], "y": [], "wells": [], "dates": [], "end": []}


def _collect_a(frame: pd.DataFrame, name: str, channels: Sequence[str], splits: Sequence[str] = ("train", "val")) -> dict:
    allowed = set(splits)
    decisions = [d for d in iter_sample_decisions(frame, SEQ_LEN) if d["reason"] is None and d["split"] in allowed]
    buckets = {split: _empty_bucket() for split in splits}
    for decision in decisions:
        window = decision["window"]
        pred = decision["pred"]
        buckets[decision["split"]]["daily"].append(window[list(channels)].astype(float).to_numpy())
        buckets[decision["split"]]["flags"].append(_flags(window))
        buckets[decision["split"]]["y"].append(float(pred["BORE_OIL_VOL"]))
        buckets[decision["split"]]["wells"].append(pred["WELL_BORE_CODE"])
        stamp = pd.Timestamp(pred["DATEPRD"]).normalize()
        buckets[decision["split"]]["dates"].append(stamp)
        buckets[decision["split"]]["end"].append(stamp)
    return buckets


def _collect_b(frame: pd.DataFrame, channels: Sequence[str], splits: Sequence[str] = ("train", "val")) -> dict:
    allowed = set(splits)
    buckets = {split: _empty_bucket() for split in splits}
    for _, group in frame.groupby("WELL_BORE_CODE", sort=True):
        group = group.sort_values("DATEPRD").reset_index(drop=True)
        dates = pd.to_datetime(group["DATEPRD"]).dt.normalize()
        mapping = {pd.Timestamp(day): i for i, day in enumerate(dates)}
        for end in range(len(group)):
            positions, reason = classify_window(dates, end, SEQ_LEN, mapping)
            if reason is not None:
                continue
            target_day = pd.Timestamp(dates.iloc[end]) + pd.Timedelta(days=1)
            if target_day not in mapping:
                continue
            target = group.iloc[mapping[target_day]]
            if str(target["split"]) not in allowed:
                continue
            if not as_bool(target["is_operating"], default=False):
                continue
            if float(target["ON_STREAM_HRS"]) > HOURS_LIMIT:
                continue
            rate = float(target["rate_per_hour"])
            if not np.isfinite(rate):
                continue
            window = group.iloc[positions]
            split = str(target["split"])
            buckets[split]["daily"].append(window[list(channels)].astype(float).to_numpy())
            buckets[split]["flags"].append(_flags(window))
            buckets[split]["y"].append(rate)
            buckets[split]["wells"].append(target["WELL_BORE_CODE"])
            buckets[split]["dates"].append(target_day)
            buckets[split]["end"].append(pd.Timestamp(dates.iloc[end]))
    return buckets


def _stack_daily(rows: list, n_channels: int) -> np.ndarray:
    if not rows:
        return np.zeros((0, SEQ_LEN, n_channels))
    return np.stack(rows, axis=0)


def prepare_splits(panel: pd.DataFrame, name: str, splits: Sequence[str] = ("train", "val")) -> Dict[str, SetBatch]:
    """Batches for the requested splits. Scaler and lag medians are fit on training rows only."""
    if name not in SET_CHANNELS:
        raise KeyError(name)
    if "train" not in splits:
        raise ValueError("train is required so the scaler can be fit")
    frame = _fill_sensors(panel)
    target_name = "BORE_OIL_VOL" if name != "B" else "rate_per_hour"
    channels = _arrangement(_fit_rows(frame), SET_CHANNELS[name], target_name)
    raw = _collect_b(frame, channels, splits) if name == "B" else _collect_a(frame, name, channels, splits)
    daily = {split: _stack_daily(raw[split]["daily"], len(channels)) for split in splits}
    scaler = StandardScaler().fit(_fit_rows(frame)[channels].astype(float).to_numpy())
    scale = np.asarray(scaler.scale_, dtype=float).copy()
    scale[scale == 0.0] = 1.0
    scaler.scale_ = scale
    for split in splits:
        block = daily[split]
        daily[split] = scaler.transform(block.reshape(-1, len(channels))).reshape(block.shape)
    lags = {split: np.zeros((len(raw[split]["y"]), 0)) for split in splits}
    if SET_HAS_LAGS[name]:
        lookup = _oil_lookup(frame)
        raw_lags = {split: _lag_matrix(raw[split]["wells"], raw[split]["dates"], lookup) for split in splits}
        med = np.nanmedian(raw_lags["train"], axis=0)
        for split in splits:
            missing = ~np.isfinite(raw_lags[split])
            if missing.any():
                raw_lags[split][missing] = np.take(med, np.where(missing)[1])
        ordered = _scale(*[raw_lags[split] for split in splits])
        lags = {split: values for split, values in zip(splits, ordered)}
    batches = {}
    for split in splits:
        flags = np.stack(raw[split]["flags"], axis=0) if raw[split]["flags"] else np.zeros((0, SEQ_LEN, 2))
        batches[split] = _pack(
            name, split, daily[split], flags, lags[split],
            raw[split]["y"], raw[split]["wells"], raw[split]["dates"], raw[split]["end"],
            channels, target_name,
        )
    return batches


def prepare_set(panel: pd.DataFrame, name: str) -> Tuple[SetBatch, SetBatch]:
    """Train and validation batches. Test rows are not materialized."""
    batches = prepare_splits(panel, name, ("train", "val"))
    return batches["train"], batches["val"]


def prepare_evaluation(panel: pd.DataFrame, name: str) -> Dict[str, SetBatch]:
    """Train, validation, and locked test. Test is for a report after the model is chosen."""
    return prepare_splits(panel, name, ("train", "val", "test"))


def previous_operating_map(panel: pd.DataFrame, column: str) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Value of `column` on the previous operating day. The current row is not included."""
    found: Dict[Tuple[str, pd.Timestamp], float] = {}
    for well, group in panel.groupby("WELL_BORE_CODE", sort=False):
        group = group.sort_values("DATEPRD")
        last = np.nan
        for row in group.itertuples(index=False):
            stamp = pd.Timestamp(row.DATEPRD).normalize()
            found[(str(well), stamp)] = float(last) if np.isfinite(last) else np.nan
            operating = as_bool(row.is_operating, default=False)
            value = float(getattr(row, column))
            if operating and np.isfinite(value):
                last = value
    return found


def moving_average_map(panel: pd.DataFrame, column: str = "rate_per_hour", window: int = 7) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Mean of up to `window` operating values strictly before this date."""
    found: Dict[Tuple[str, pd.Timestamp], float] = {}
    fallback = float(panel.loc[(panel["split"].astype(str) == "train") & _operating_mask(panel), column].astype(float).median())
    for well, group in panel.groupby("WELL_BORE_CODE", sort=False):
        group = group.sort_values("DATEPRD")
        history: List[float] = []
        for row in group.itertuples(index=False):
            stamp = pd.Timestamp(row.DATEPRD).normalize()
            found[(str(well), stamp)] = float(np.mean(history[-window:])) if history else fallback
            operating = as_bool(row.is_operating, default=False)
            value = float(getattr(row, column))
            if operating and np.isfinite(value):
                history.append(value)
    return found


def oil_gas_ratio_map(panel: pd.DataFrame) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Same-day gas times the previous operating oil/gas ratio. The ratio updates after the row."""
    ratios: Dict[str, float] = {}
    train = panel.loc[(panel["split"].astype(str) == "train") & _operating_mask(panel)]
    usable = train.loc[(train["BORE_GAS_VOL"].astype(float) > 0) & (train["BORE_OIL_VOL"].astype(float) > 0)]
    fallback = float((usable["BORE_OIL_VOL"] / usable["BORE_GAS_VOL"]).median()) if len(usable) else 0.0
    found: Dict[Tuple[str, pd.Timestamp], float] = {}
    ordered = panel.sort_values(["WELL_BORE_CODE", "DATEPRD"])
    for row in ordered.itertuples(index=False):
        well = str(row.WELL_BORE_CODE)
        stamp = pd.Timestamp(row.DATEPRD).normalize()
        ratio = ratios.get(well, fallback)
        found[(well, stamp)] = float(row.BORE_GAS_VOL) * float(ratio)
        gas = float(row.BORE_GAS_VOL)
        oil = float(row.BORE_OIL_VOL)
        if as_bool(row.is_operating, default=False) and gas > 0.0 and oil > 0.0:
            ratios[well] = oil / gas
    return found


def align_map(mapping: Dict[Tuple[str, pd.Timestamp], float], wells, dates, fallback: float = np.nan) -> np.ndarray:
    out = np.empty(len(wells), dtype=np.float64)
    for i, (well, day) in enumerate(zip(wells, dates)):
        value = mapping.get((str(well), pd.Timestamp(day).normalize()), fallback)
        out[i] = fallback if value is None or not np.isfinite(value) else float(value)
    return out
