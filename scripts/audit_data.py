#!/usr/bin/env python
"""Re-run the data audit summary used for docs/DATA_AUDIT.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import filter_production_wells, load_daily_production
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    df = load_daily_production(cfg["paths"]["raw_xlsx"], cfg["paths"]["raw_sheet"])
    prod, _ = filter_production_wells(
        df,
        cfg["wells"]["production"],
        cfg["wells"]["excluded_injectors"],
    )
    print("Raw rows:", len(df))
    print("Production wells (5):", sorted(prod["WELL_BORE_CODE"].unique()))
    print("Production rows:", len(prod))
    print("Date range:", prod["DATEPRD"].min(), "->", prod["DATEPRD"].max())
    print("ON_STREAM_HRS==0:", int((prod["ON_STREAM_HRS"] == 0).sum()))
    print("Partial hours:", int(((prod["ON_STREAM_HRS"] > 0) & (prod["ON_STREAM_HRS"] < 24)).sum()))
    print("See docs/DATA_AUDIT.md for the full written report.")


if __name__ == "__main__":
    main()
