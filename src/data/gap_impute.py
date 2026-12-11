"""Calendar-gap inventory and causal imputation for the 10-day window."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.model_images import DROP_GAP, SEQ_LEN, as_bool, iter_sample_decisions
from src.features.physical_a1 import A1_BASE_SENSORS


def gap_train_samples(panel: pd.DataFrame, seq_len: int = SEQ_LEN) -> pd.DataFrame:
    """Train prediction days dropped because a calendar date inside the window is absent."""
    by_well = {
        well: set(pd.to_datetime(g["DATEPRD"]).dt.normalize().tolist())
        for well, g in panel.groupby("WELL_BORE_CODE", sort=False)
    }
    rows = []
    for decision in iter_sample_decisions(panel, seq_len):
        if decision["split"] != "train" or decision["reason"] != DROP_GAP:
            continue
        pred = pd.Timestamp(decision["date"])
        missing = _missing_dates(by_well[decision["well"]], pred, seq_len)
        rows.append(
            {
                "WELL_BORE_CODE": decision["well"],
                "DATEPRD": pred.strftime("%Y-%m-%d"),
                "year": int(pred.year),
                "n_missing_dates": len(missing),
                "missing_dates": ";".join(d.strftime("%Y-%m-%d") for d in missing),
            }
        )
    return pd.DataFrame(rows)


def missing_date_rows(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in samples.itertuples(index=False):
        for raw in str(record.missing_dates).split(";"):
            if not raw:
                continue
            rows.append(
                {
                    "WELL_BORE_CODE": record.WELL_BORE_CODE,
                    "sample_date": record.DATEPRD,
                    "missing_date": raw,
                    "year": int(raw[:4]),
                }
            )
    return pd.DataFrame(rows)


def classify_missing_date(
    well: str,
    missing_date,
    raw_dates: Iterable[Tuple[str, pd.Timestamp]],
    cleaning_rules: Dict[Tuple[str, pd.Timestamp], str],
    sensor_nan: Iterable[Tuple[str, pd.Timestamp]] = (),
) -> str:
    """Cause of a date that is inside a window but not in the model panel."""
    key = (str(well), pd.Timestamp(missing_date).normalize())
    raw = raw_dates if isinstance(raw_dates, set) else {(str(w), pd.Timestamp(d).normalize()) for w, d in raw_dates}
    nan_keys = sensor_nan if isinstance(sensor_nan, set) else {(str(w), pd.Timestamp(d).normalize()) for w, d in sensor_nan}
    if isinstance(cleaning_rules, dict):
        rules = cleaning_rules
    else:
        rules = {(str(w), pd.Timestamp(d).normalize()): rule for (w, d), rule in cleaning_rules.items()}
    if key not in raw:
        return "absent_in_raw"
    if key in rules:
        return "removed_by_cleaning:" + rules[key]
    if key in nan_keys:
        return "removed_missing_sensor_values"
    return "absent_from_panel_unclassified"


def _missing_dates(well_dates: set, pred: pd.Timestamp, seq_len: int) -> List[pd.Timestamp]:
    needed = [pd.Timestamp(pred).normalize() - pd.Timedelta(days=seq_len - 1 - k) for k in range(seq_len)]
    return [d for d in needed if d not in well_dates]


def causal_imputed_window(
    well_frame: pd.DataFrame,
    pred_date,
    medians: Dict[str, float],
    seq_len: int = SEQ_LEN,
    sensors: Sequence[str] = tuple(A1_BASE_SENSORS),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """10-day window. Missing days copy the latest earlier row. Nothing after the day is read.

    Returns sensors (T, F), is_shutin (T,), is_partial (T,), missing (T,).
    """
    frame = well_frame.sort_values("DATEPRD").copy()
    frame["DATEPRD"] = pd.to_datetime(frame["DATEPRD"]).dt.normalize()
    if frame["DATEPRD"].duplicated().any():
        raise AssertionError("Duplicate dates in a well frame")
    indexed = frame.set_index("DATEPRD", drop=False)
    pred = pd.Timestamp(pred_date).normalize()
    needed = [pred - pd.Timedelta(days=seq_len - 1 - k) for k in range(seq_len)]
    sensors_out = np.zeros((seq_len, len(sensors)), dtype=float)
    shut = np.zeros(seq_len, dtype=float)
    partial = np.zeros(seq_len, dtype=float)
    missing = np.zeros(seq_len, dtype=float)
    for i, day in enumerate(needed):
        if day in indexed.index:
            row = indexed.loc[day]
            sensors_out[i] = [float(row[c]) for c in sensors]
            shut[i] = float(as_bool(row["is_shutin"], default=False)) if "is_shutin" in frame.columns else 0.0
            partial[i] = float(as_bool(row["is_partial"], default=False)) if "is_partial" in frame.columns else 0.0
            missing[i] = 0.0
            continue
        earlier = frame.loc[frame["DATEPRD"] < day]
        missing[i] = 1.0
        if earlier.empty:
            sensors_out[i] = [float(medians[c]) for c in sensors]
        else:
            row = earlier.iloc[-1]
            sensors_out[i] = [float(row[c]) for c in sensors]
        shut[i] = 0.0
        partial[i] = 0.0
    return sensors_out, shut, partial, missing
