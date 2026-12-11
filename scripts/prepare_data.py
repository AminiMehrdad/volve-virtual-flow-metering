#!/usr/bin/env python
"""Build leakage-aware processed datasets + data card."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.prepare import prepare_dataset
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    card = prepare_dataset(cfg)
    print("prepare_data complete.")
    print(json.dumps({"stages": card["stages"]}, indent=2, default=str))
    print("Wrote:")
    print("  data/processed/daily_processed.csv")
    print("  data/processed/per_well/*.csv")
    print("  data/processed/data_card.json")
    print("  docs/DATA_CARD.md")
    print("  outputs/exclusions.csv")
    print("  outputs/trimmed_runs.csv")
    print("  outputs/midlife_shutin_runs.csv")
    print("  outputs/hours_gt_24.csv")
    print("  outputs/inconsistencies.csv")
    print("  outputs/inconsistency_examples_*.csv")
    print("Review docs/DATA_CARD.md; then choose a split in docs/SPLIT_CANDIDATES.md")


if __name__ == "__main__":
    main()
