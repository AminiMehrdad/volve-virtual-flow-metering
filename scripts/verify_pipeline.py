#!/usr/bin/env python
"""
Re-run from raw and verify processed hash + baseline metrics reproduce.
Exit non-zero on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.prepare import prepare_dataset
from src.utils.integrity import dataframe_content_hash, verify_raw_manifest
from src.utils.io import load_yaml, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--tol", type=float, default=1e-8, help="metric absolute tolerance")
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    print("1) Verify raw manifest...")
    verify_raw_manifest()
    print("   OK")

    print("2) Re-run prepare_data...")
    cfg = load_yaml(args.config)
    # capture previous hash if present
    meta_path = resolve_path("data/processed/metadata.json")
    prev_hash = None
    if meta_path.exists():
        prev_hash = json.loads(meta_path.read_text()).get("processed_content_hash")

    prepare_dataset(cfg)
    meta = json.loads(meta_path.read_text())
    new_hash = meta["processed_content_hash"]
    recon = meta["reconciliation"]
    print("   processed_content_hash:", new_hash)
    print("   reconciliation:", recon)
    if not recon.get("n_raw_equals_kept_plus_dropped"):
        print("FAIL: reconciliation broken", recon)
        return 1
    if prev_hash is not None and prev_hash != new_hash:
        print(f"FAIL: processed hash changed {prev_hash} -> {new_hash}")
        return 1
    print("   OK")

    if args.skip_baselines:
        return 0

    metrics_path = resolve_path("outputs/baselines/baseline_metrics.csv")
    if not metrics_path.exists():
        print("No prior baseline metrics; skipping metric reproduce check.")
        return 0

    print("3) Re-run baselines and compare metrics...")
    prev = pd.read_csv(metrics_path)
    import subprocess

    rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "run_baselines.py")])
    if rc != 0:
        print("FAIL: run_baselines returned", rc)
        return rc
    new = pd.read_csv(metrics_path)
    # compare on keys
    keys = ["task", "feature_set", "scope", "well", "model", "split", "slice", "target"]
    keys = [k for k in keys if k in prev.columns and k in new.columns]
    merged = prev.merge(new, on=keys, suffixes=("_old", "_new"), how="inner")
    if len(merged) == 0:
        print("FAIL: no overlapping metric rows")
        return 1
    bad = []
    for col in ["R2", "MAE", "MSE", "RMSE"]:
        if f"{col}_old" not in merged.columns:
            continue
        delta = (merged[f"{col}_old"] - merged[f"{col}_new"]).abs()
        # allow nan==nan
        mask = ~(merged[f"{col}_old"].isna() & merged[f"{col}_new"].isna())
        if (delta[mask] > args.tol).any():
            bad.append(col)
    if bad:
        print("FAIL: metric drift in", bad)
        return 1
    print(f"   OK ({len(merged)} rows within tol={args.tol})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
