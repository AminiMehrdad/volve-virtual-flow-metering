#!/usr/bin/env python
"""Generate manuscript tables from CSV logs only (no hand-typed numbers)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import resolve_path
from src.utils.tables import df_to_markdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="outputs/baselines/baseline_metrics.csv")
    parser.add_argument("--run-meta", default="outputs/baselines/run_meta.json")
    parser.add_argument("--out-dir", default="results/tables")
    args = parser.parse_args()

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(resolve_path(args.run_meta).read_text()) if resolve_path(args.run_meta).exists() else {}
    m = pd.read_csv(resolve_path(args.metrics))

    # Table: TEST pooled operating
    t1 = m[(m.split == "test") & (m.slice == "operating") & (m.scope == "pooled")].copy()
    t1_path = out_dir / "table_test_pooled_operating.csv"
    t1.to_csv(t1_path, index=False)
    sidecar = {
        "table": "table_test_pooled_operating",
        "run_id": meta.get("run_id"),
        "config_hash": meta.get("config_hash"),
        "git_commit": meta.get("git_commit"),
        "seed": meta.get("seed"),
        "seed_list": meta.get("seed_list") or [meta.get("seed")],
        "source_csv": args.metrics,
        "n_rows": int(len(t1)),
    }
    (out_dir / "table_test_pooled_operating.meta.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (out_dir / "table_test_pooled_operating.md").write_text(df_to_markdown(t1) + "\n", encoding="utf-8")

    # Table: pooled vs single matched
    t2 = m[m.scope.isin(["pooled_on_well_testrows", "single_well"])].copy()
    t2.to_csv(out_dir / "table_pooled_vs_single_matched.csv", index=False)
    (out_dir / "table_pooled_vs_single_matched.meta.json").write_text(
        json.dumps({**sidecar, "table": "table_pooled_vs_single_matched", "n_rows": int(len(t2))}, indent=2),
        encoding="utf-8",
    )

    print("Wrote tables to", out_dir)


if __name__ == "__main__":
    main()
