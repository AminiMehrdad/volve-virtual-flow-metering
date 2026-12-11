"""Verify the 5 production wells match the manuscript."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.load import filter_production_wells, load_daily_production
from src.utils.io import load_yaml


EXPECTED = {
    "NO 15/9-F-1 C",
    "NO 15/9-F-11 H",
    "NO 15/9-F-12 H",
    "NO 15/9-F-14 H",
    "NO 15/9-F-15 D",
}


def test_five_production_wells():
    cfg = load_yaml("configs/default.yaml")
    df = load_daily_production(cfg["paths"]["raw_xlsx"], cfg["paths"]["raw_sheet"])
    prod, dropped = filter_production_wells(
        df, cfg["wells"]["production"], cfg["wells"]["excluded_injectors"]
    )
    found = set(prod["WELL_BORE_CODE"].unique())
    assert found == EXPECTED
    assert "NO 15/9-F-4 AH" not in found
    assert "NO 15/9-F-5 AH" not in found
    assert len(dropped) > 0
    assert "raw_row_id" in prod.columns


def test_no_duplicate_dates_per_well():
    cfg = load_yaml("configs/default.yaml")
    df = load_daily_production(cfg["paths"]["raw_xlsx"], cfg["paths"]["raw_sheet"])
    prod, _ = filter_production_wells(
        df, cfg["wells"]["production"], cfg["wells"]["excluded_injectors"]
    )
    dups = prod.duplicated(subset=["WELL_BORE_CODE", "DATEPRD"]).sum()
    assert dups == 0
