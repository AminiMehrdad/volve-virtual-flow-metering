#!/usr/bin/env python
"""Apply chosen global calendar cutoffs to processed data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.splits_global import assign_global_split, per_well_split_counts
from src.utils.io import project_root, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--processed", default="data/processed/daily_processed.csv")
    args = parser.parse_args()

    with open(resolve_path(args.splits), encoding="utf-8") as f:
        splits = yaml.safe_load(f)
    if splits.get("status") != "chosen" or not splits.get("chosen_cutoffs"):
        raise SystemExit("splits.yaml has no chosen cutoffs")

    cut = splits["chosen_cutoffs"]
    df = pd.read_csv(resolve_path(args.processed), parse_dates=["DATEPRD"])
    df = assign_global_split(df, cut["train_end"], cut["val_end"])
    out = resolve_path("data/processed/daily_with_split.csv")
    df.to_csv(out, index=False)
    counts = per_well_split_counts(df)
    counts.to_csv(resolve_path("outputs/split_counts_chosen.csv"), index=False)
    meta = {
        "chosen": splits["chosen"],
        "train_end": cut["train_end"],
        "val_end": cut["val_end"],
        "pooled": {
            "n_train": int((df.split == "train").sum()),
            "n_val": int((df.split == "val").sum()),
            "n_test": int((df.split == "test").sum()),
        },
    }
    resolve_path("data/processed/split_applied.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out}")
    print(meta)


if __name__ == "__main__":
    main()
