"""Feature engineering with calendar-date lags (never row-based shifts)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils.leakage import FeatureProvenance


def add_calendar_features(df: pd.DataFrame, date_col: str = "DATEPRD") -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    out["year"] = dt.dt.year.astype(int)
    out["month"] = dt.dt.month.astype(int)
    out["day"] = dt.dt.day.astype(int)
    out["weekday"] = dt.dt.weekday.astype(int)
    return out


def add_calendar_tplus1(df: pd.DataFrame, date_col: str = "DATEPRD") -> pd.DataFrame:
    out = df.copy()
    nxt = pd.to_datetime(out[date_col]) + pd.Timedelta(days=1)
    out["year_tplus1"] = nxt.dt.year.astype(int)
    out["month_tplus1"] = nxt.dt.month.astype(int)
    out["day_tplus1"] = nxt.dt.day.astype(int)
    out["weekday_tplus1"] = nxt.dt.weekday.astype(int)
    return out


def calendar_shift_per_well(
    df: pd.DataFrame,
    column: str,
    lag_days: int,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.Series:
    """
    Shift `column` by `lag_days` calendar days within each well.
    Reindexes to a complete daily calendar so a one-day gap does not
    incorrectly pull the previous *row*.
    Returns a Series aligned to df.index.
    """
    if lag_days < 1:
        raise ValueError("lag_days must be >= 1")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.groupby(well_col, sort=False):
        g = g.sort_values(date_col)
        s = g.set_index(pd.to_datetime(g[date_col]))[column].astype(float)
        # collapse duplicate dates if any by keeping last
        s = s[~s.index.duplicated(keep="last")]
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s_full = s.reindex(full_idx)
        shifted = s_full.shift(lag_days)
        # map back only to observed dates in g
        mapped = g[date_col].map(lambda d: shifted.get(pd.Timestamp(d), np.nan))
        out.loc[g.index] = mapped.to_numpy()
    return out


def add_rate_per_hour(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hrs = out["ON_STREAM_HRS"].astype(float)
    oil = out["BORE_OIL_VOL"].astype(float)
    rate = oil / hrs
    rate = rate.where(hrs > 0)
    if "exclude_from_rate_per_hour" in out.columns:
        rate = rate.mask(out["exclude_from_rate_per_hour"].astype(bool))
    out["rate_per_hour"] = rate
    return out


def add_last_operating_rate(
    df: pd.DataFrame,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.DataFrame:
    """Causal previous operating-day rate (calendar-ordered, skips shut-ins)."""
    out = df.sort_values([well_col, date_col]).copy()
    values: List[float] = []
    for _, g in out.groupby(well_col, sort=False):
        last = np.nan
        rates = g["rate_per_hour"].to_numpy(dtype=float)
        operating = g["is_operating"].to_numpy()
        for i in range(len(g)):
            values.append(last)
            if operating[i] and np.isfinite(rates[i]):
                last = float(rates[i])
    out["last_operating_rate"] = values
    return out


def add_operating_rate_lags_per_well(
    df: pd.DataFrame,
    lags: Sequence[int],
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> Tuple[pd.DataFrame, List[FeatureProvenance]]:
    """
    Lags over the operating-day rate sequence (shut-ins skipped), still within-well only.
    """
    out = df.sort_values([well_col, date_col]).copy()
    for lag in lags:
        out[f"rate_per_hour_lag{lag}_operating"] = np.nan

    provenances = [
        FeatureProvenance(
            name=f"rate_per_hour_lag{lag}_operating",
            task="B",
            source_columns=["rate_per_hour"],
            max_allowed_offset=-lag,
        )
        for lag in lags
    ]

    for _, g in out.groupby(well_col, sort=False):
        idx = g.index.to_numpy()
        rates = g["rate_per_hour"].to_numpy(dtype=float)
        operating = g["is_operating"].to_numpy()
        hist: List[float] = []
        for i in range(len(g)):
            for lag in lags:
                col = f"rate_per_hour_lag{lag}_operating"
                if len(hist) >= lag:
                    out.at[idx[i], col] = hist[-lag]
            if operating[i] and np.isfinite(rates[i]):
                hist.append(float(rates[i]))
    return out, provenances


def add_column_lags_per_well(
    df: pd.DataFrame,
    columns: Sequence[str],
    lags: Sequence[int],
    well_col: str = "WELL_BORE_CODE",
    task: str = "B",
) -> Tuple[pd.DataFrame, List[FeatureProvenance]]:
    """Calendar-day lags per well for the given columns."""
    out = df.copy()
    provenances: List[FeatureProvenance] = []
    for col in columns:
        for lag in lags:
            name = f"{col}_lag{lag}"
            out[name] = calendar_shift_per_well(out, col, lag, well_col=well_col)
            provenances.append(
                FeatureProvenance(
                    name=name,
                    task=task,
                    source_columns=[col],
                    max_allowed_offset=-lag,
                )
            )
    return out, provenances


def add_oil_lags_per_well(
    df: pd.DataFrame,
    lags: Sequence[int],
    well_col: str = "WELL_BORE_CODE",
    value_col: str = "BORE_OIL_VOL",
) -> Tuple[pd.DataFrame, List[FeatureProvenance]]:
    return add_column_lags_per_well(df, [value_col], lags, well_col=well_col, task="A")


def add_well_one_hot(
    df: pd.DataFrame,
    wells: Sequence[str],
    well_col: str = "WELL_BORE_CODE",
    enabled: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    if not enabled:
        return out
    for w in wells:
        safe = w.replace(" ", "_").replace("/", "_")
        out[f"well_{safe}"] = (out[well_col] == w).astype(int)
    return out


def well_slug(well: str) -> str:
    return well.replace(" ", "_").replace("/", "_").replace("NO_", "")
