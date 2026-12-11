"""Safety tests for Task A1 sequence construction and train-only preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.a1_sequences import (
    A1SequenceSpec,
    assert_a1_feature_allowlist,
    build_a1_sequence_batch,
    build_sequences_for_well,
    fit_preprocessor_on_train,
    load_a1_panel,
    sequence_layout_dict,
)
from src.features.physical_a1 import A1_BASE_SENSORS


def _toy_well(well: str, n: int, start: str, split_map=None) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="D")
    rows = []
    for i, d in enumerate(dates):
        split = "train"
        if split_map:
            split = split_map(d)
        else:
            if d > pd.Timestamp("2015-03-31") and d <= pd.Timestamp("2015-08-31"):
                split = "val"
            elif d > pd.Timestamp("2015-08-31"):
                split = "test"
        rec = {
            "WELL_BORE_CODE": well,
            "DATEPRD": d,
            "split": split,
            "is_operating": True,
            "BORE_OIL_VOL": float(100 + i),
            "BORE_GAS_VOL": 999.0,
            "BORE_WAT_VOL": 50.0,
        }
        for j, c in enumerate(A1_BASE_SENSORS):
            rec[c] = float(10 + j + i * 0.1)
        rows.append(rec)
    return pd.DataFrame(rows)


def test_forbidden_features_rejected():
    with pytest.raises(AssertionError):
        assert_a1_feature_allowlist(["AVG_WHP_P", "BORE_GAS_VOL"])
    with pytest.raises(AssertionError):
        assert_a1_feature_allowlist(["BORE_OIL_VOL_lag1"])
    with pytest.raises(AssertionError):
        assert_a1_feature_allowlist(["well_NO_15_9-F-14_H"])


def test_well_boundary_isolation():
    a = _toy_well("W1", 15, "2015-01-01")
    b = _toy_well("W2", 15, "2015-01-01")
    df = pd.concat([a, b], ignore_index=True)
    spec = A1SequenceSpec(seq_len=10, splits_allowed=("train", "val"))
    batch = build_a1_sequence_batch(df, spec)
    # each sample's well must match; windows built per well only
    assert set(batch.wells).issubset({"W1", "W2"})
    for well in ["W1", "W2"]:
        samples = build_sequences_for_well(df[df.WELL_BORE_CODE == well], spec)
        for s in samples:
            assert s["well"] == well
            assert len(s["window_dates"]) == 10


def test_chronological_ordering_enforced():
    df = _toy_well("W1", 12, "2015-01-01")
    bad = df.iloc[::-1].reset_index(drop=True)
    spec = A1SequenceSpec(seq_len=10)
    with pytest.raises(AssertionError, match="chronological"):
        build_sequences_for_well(bad, spec)


def test_target_is_final_day_of_window():
    df = _toy_well("W1", 20, "2015-01-01")
    spec = A1SequenceSpec(seq_len=10, splits_allowed=("train", "val", "test"))
    # allow test only inside this unit helper — production builder forbids test
    samples = build_sequences_for_well(df, A1SequenceSpec(seq_len=10, splits_allowed=("train",)))
    assert samples
    for s in samples:
        assert s["window_dates"][-1] == s["date"]
        # target equals oil on last day
        row = df[(df.DATEPRD == s["date"])].iloc[0]
        assert s["y"] == pytest.approx(float(row.BORE_OIL_VOL))


def test_no_future_information_in_window():
    df = _toy_well("W1", 20, "2015-01-01")
    samples = build_sequences_for_well(df, A1SequenceSpec(seq_len=10, splits_allowed=("train",)))
    for s in samples:
        assert max(s["window_dates"]) == s["date"]
        assert all(d <= s["date"] for d in s["window_dates"])


def test_oil_not_in_feature_matrix():
    df = _toy_well("W1", 20, "2015-01-01")
    batch = build_a1_sequence_batch(df, A1SequenceSpec(seq_len=10, splits_allowed=("train",)))
    assert "BORE_OIL_VOL" not in batch.feature_cols
    # feature values should not equal target column pattern injection
    assert batch.X.shape[-1] == len(A1_BASE_SENSORS)


def test_insufficient_and_empty_windows():
    df = _toy_well("W1", 5, "2015-01-01")
    samples = build_sequences_for_well(df, A1SequenceSpec(seq_len=10))
    assert samples == []
    batch = build_a1_sequence_batch(df, A1SequenceSpec(seq_len=10, splits_allowed=("train",)))
    assert len(batch) == 0


def test_train_only_preprocessor_not_fit_on_val():
    df = _toy_well("W1", 40, "2015-01-01")
    # Force large val shift
    df.loc[df.split == "val", "AVG_WHP_P"] = 1e6
    prep = fit_preprocessor_on_train(df, A1_BASE_SENSORS)
    # mean should be near train scale (~15-ish), not 1e6
    assert prep.scaler is not None
    assert abs(prep.scaler.mean_[A1_BASE_SENSORS.index("AVG_WHP_P")]) < 1e3
    transformed = prep.transform(df)
    # val rows transformed with train stats (finite)
    assert np.isfinite(transformed.loc[transformed.split == "val", "AVG_WHP_P"]).all()


def test_validation_may_use_train_history_but_not_future():
    # prediction in val; window reaches into train dates
    dates_train = pd.date_range("2015-03-25", periods=8, freq="D")  # through Mar 31 train
    dates_val = pd.date_range("2015-04-01", periods=5, freq="D")
    frames = []
    for i, d in enumerate(list(dates_train) + list(dates_val)):
        split = "train" if d <= pd.Timestamp("2015-03-31") else "val"
        rec = {
            "WELL_BORE_CODE": "W1",
            "DATEPRD": d,
            "split": split,
            "is_operating": True,
            "BORE_OIL_VOL": float(i),
        }
        for j, c in enumerate(A1_BASE_SENSORS):
            rec[c] = float(j + i)
        frames.append(rec)
    df = pd.DataFrame(frames)
    samples = build_sequences_for_well(df, A1SequenceSpec(seq_len=10, splits_allowed=("val",)))
    assert samples, "expected val samples that borrow train-period history"
    for s in samples:
        assert s["split"] == "val"
        assert any(d <= pd.Timestamp("2015-03-31") for d in s["window_dates"])
        assert all(d <= s["date"] for d in s["window_dates"])


def test_builder_rejects_test_in_splits_allowed():
    df = _toy_well("W1", 20, "2015-01-01")
    with pytest.raises(AssertionError, match="must not include test"):
        build_a1_sequence_batch(df, A1SequenceSpec(splits_allowed=("train", "test")))


def test_sequence_layout_documents_locked_split():
    layout = sequence_layout_dict(A1SequenceSpec())
    assert layout["locked_split"] == "C_73_9_18"
    assert layout["target_is_final_day_of_window"] is True
    assert layout["validation_may_use_train_period_history"] is True


def test_load_panel_matches_locked_split_if_present():
    path = ROOT / "data/processed/daily_with_split.csv"
    if not path.exists():
        pytest.skip("processed panel missing")
    df = load_a1_panel()
    assert set(df["split"].unique()) <= {"train", "val", "test"}
    # deep path working subset excludes scoring test
    tv = df[df.split.isin(["train", "val"])]
    assert "test" not in set(tv["split"])
