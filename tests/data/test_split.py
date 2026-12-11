"""Chronological split invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.split import chronological_split_per_well, iter_lowo_folds


def _toy_well_frame():
    rows = []
    for well in ["W1", "W2"]:
        for i in range(20):
            rows.append(
                {
                    "WELL_BORE_CODE": well,
                    "DATEPRD": pd.Timestamp("2010-01-01") + pd.Timedelta(days=i),
                    "BORE_OIL_VOL": float(i),
                }
            )
    return pd.DataFrame(rows)


def test_chronological_no_shuffle_and_order():
    df = _toy_well_frame()
    out, bounds = chronological_split_per_well(df, {"train": 0.7, "val": 0.15, "test": 0.15})
    assert set(out["split"]) == {"train", "val", "test"}
    for well, g in out.groupby("WELL_BORE_CODE"):
        g = g.sort_values("DATEPRD")
        # once test starts, no train/val after
        labels = list(g["split"])
        assert labels == sorted(labels, key=lambda s: {"train": 0, "val": 1, "test": 2}[s])
        # dates increase
        assert g["DATEPRD"].is_monotonic_increasing
    assert len(bounds) == 2


def test_lowo_has_five_folds_for_five_wells():
    wells = [
        "NO 15/9-F-1 C",
        "NO 15/9-F-11 H",
        "NO 15/9-F-12 H",
        "NO 15/9-F-14 H",
        "NO 15/9-F-15 D",
    ]
    folds = list(iter_lowo_folds(wells))
    assert len(folds) == 5
    held = {h for h, _ in folds}
    assert held == set(wells)
