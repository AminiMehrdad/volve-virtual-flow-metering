"""
Input windows for Task A / Task B.

Task A: window days [t-L+1, ..., t] predict target at t  (L=10 => t-9..t)
Task B: window days [t-L+1, ..., t] predict target at t+1
        (no future measurements inside the window)

Bidirectional layers (if used later) may only run inside the past window;
they must not see the prediction-day future beyond the window end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowSpec:
    length: int = 10
    predict_offset: int = 0  # 0 => Task A; 1 => Task B


class WindowLeakageError(AssertionError):
    pass


def window_day_offsets(spec: WindowSpec) -> List[int]:
    """Offsets relative to anchor day t (last day of input window)."""
    return list(range(-(spec.length - 1), 1))  # e.g. -9..0


def assert_window_has_no_future(
    window_dates: Sequence[pd.Timestamp],
    prediction_date: pd.Timestamp,
    spec: WindowSpec,
) -> None:
    """
    Every window date must be <= anchor t.
    prediction_date = t + predict_offset.
    For Task B, window end == t == prediction_date - 1 day.
    """
    if len(window_dates) != spec.length:
        raise WindowLeakageError(f"expected {spec.length} days, got {len(window_dates)}")
    t = pd.Timestamp(prediction_date) - pd.Timedelta(days=spec.predict_offset)
    for d in window_dates:
        if pd.Timestamp(d) > t:
            raise WindowLeakageError(
                f"window contains future day {d} beyond anchor t={t.date()} "
                f"(prediction={pd.Timestamp(prediction_date).date()}, offset={spec.predict_offset})"
            )
    # window must end at t
    if pd.Timestamp(window_dates[-1]) != t:
        raise WindowLeakageError(
            f"window must end at anchor t={t.date()}, got {pd.Timestamp(window_dates[-1]).date()}"
        )


def assert_bidirectional_only_inside_past_window(
    sequence_dates: Sequence[pd.Timestamp],
    prediction_date: pd.Timestamp,
    spec: WindowSpec,
) -> None:
    """BiLSTM/BiGRU may reverse within the past window only — still no future beyond t."""
    assert_window_has_no_future(sequence_dates, prediction_date, spec)


def build_calendar_windows_for_well(
    dates: Sequence[pd.Timestamp],
    spec: WindowSpec,
) -> List[dict]:
    """
    For observed dates that can serve as prediction dates, build window date lists.
    Uses calendar days (gaps allowed as missing members — caller handles NaNs).
    """
    date_set = {pd.Timestamp(d).normalize() for d in dates}
    out = []
    for d in sorted(date_set):
        pred = d  # prediction date candidate
        t = pred - pd.Timedelta(days=spec.predict_offset)
        win = [t + pd.Timedelta(days=off) for off in window_day_offsets(spec)]
        # require anchor t observed for Task B; for Task A prediction day is t and must be observed
        if spec.predict_offset == 0:
            if pred not in date_set:
                continue
        else:
            if t not in date_set or pred not in date_set:
                continue
        assert_window_has_no_future(win, pred, spec)
        out.append({"prediction_date": pred, "anchor_t": t, "window_dates": win})
    return out
