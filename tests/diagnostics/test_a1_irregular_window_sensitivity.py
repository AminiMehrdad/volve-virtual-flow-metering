"""Tests for contiguous-window filter used in irregular-window sensitivity."""

from __future__ import annotations

import pandas as pd

from src.diagnostics.a1_irregular_window_sensitivity import (
    adjacent_day_deltas,
    filter_contiguous_samples,
    is_contiguous_calendar_window,
    training_window_counts,
)


def test_contiguous_all_deltas_eq_1():
    dates = list(pd.date_range("2015-01-01", periods=10, freq="D"))
    assert adjacent_day_deltas(dates) == [1] * 9
    assert is_contiguous_calendar_window(dates) is True


def test_irregular_gap_not_contiguous():
    dates = list(pd.to_datetime(
        [
            "2015-01-01",
            "2015-01-02",
            "2015-01-03",
            "2015-01-04",
            "2015-01-05",
            "2015-01-06",
            "2015-01-07",
            "2015-01-08",
            "2015-01-09",
            "2015-01-12",  # gap of 3 days from prior
        ]
    ))
    assert is_contiguous_calendar_window(dates) is False
    assert max(adjacent_day_deltas(dates)) == 3


def test_max_gap_1_but_not_all_eq_1_impossible_for_positive_ints():
    # With integer day deltas >= 1, max_gap<=1 iff all deltas==1.
    dates = list(pd.date_range("2014-06-01", periods=10, freq="D"))
    assert max(adjacent_day_deltas(dates)) == 1
    assert is_contiguous_calendar_window(dates) is True


def test_filter_contiguous_samples():
    cont = {
        "well": "W1",
        "date": pd.Timestamp("2015-01-10"),
        "window_dates": list(pd.date_range("2015-01-01", periods=10, freq="D")),
        "split": "train",
        "y": 1.0,
        "X": None,
    }
    irreg = {
        "well": "W1",
        "date": pd.Timestamp("2015-01-20"),
        "window_dates": list(
            pd.to_datetime(
                [
                    "2015-01-11",
                    "2015-01-12",
                    "2015-01-13",
                    "2015-01-14",
                    "2015-01-15",
                    "2015-01-16",
                    "2015-01-17",
                    "2015-01-18",
                    "2015-01-19",
                    "2015-01-22",
                ]
            )
        ),
        "split": "train",
        "y": 2.0,
        "X": None,
    }
    kept = filter_contiguous_samples([cont, irreg])
    assert len(kept) == 1
    assert kept[0]["date"] == cont["date"]


def test_training_window_counts_per_well():
    def _s(well, date, contiguous: bool):
        if contiguous:
            wd = list(pd.date_range(date - pd.Timedelta(days=9), periods=10, freq="D"))
        else:
            wd = list(pd.date_range(date - pd.Timedelta(days=11), periods=9, freq="D"))
            wd.append(date)
        return {
            "well": well,
            "date": date,
            "window_dates": wd,
            "split": "train",
            "y": 0.0,
        }

    train_all = [
        _s("WA", pd.Timestamp("2015-02-10"), True),
        _s("WA", pd.Timestamp("2015-02-11"), False),
        _s("WB", pd.Timestamp("2015-02-10"), True),
    ]
    train_c = filter_contiguous_samples(train_all)
    counts = training_window_counts(train_all, train_c)
    assert counts["n_train_original"] == 3
    assert counts["n_train_contiguous"] == 2
    assert counts["n_train_irregular_excluded"] == 1
    by_well = {r["well"]: r for r in counts["per_well"]}
    assert by_well["WA"]["n_train_original"] == 2
    assert by_well["WA"]["n_train_contiguous"] == 1
    assert by_well["WB"]["n_train_contiguous"] == 1
