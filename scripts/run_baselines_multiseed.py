#!/usr/bin/env python
"""Run classical baselines for ≥5 seeds and aggregate mean±std tables."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.integrity import sha256_json
from src.utils.io import git_commit_hash, resolve_path
from src.utils.tables import df_to_markdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines-config", default="configs/baselines_multiseed.yaml")
    parser.add_argument("--splits-config", default="configs/splits.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(resolve_path(args.baselines_config).read_text(encoding="utf-8"))
    seeds = [int(s) for s in (cfg.get("seed_list") or [cfg.get("seed", 42)])]
    out_root = resolve_path(cfg.get("outputs_dir", "outputs/baselines_multiseed"))
    out_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    all_rows = []
    per_seed_meta = []
    for seed in seeds:
        seed_cfg = dict(cfg)
        seed_cfg["seed"] = seed
        seed_cfg["seed_list"] = [seed]
        seed_cfg["bootstrap"] = dict(cfg.get("bootstrap") or {})
        seed_cfg["bootstrap"]["seed"] = seed
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_cfg["outputs_dir"] = str(seed_dir.relative_to(ROOT))
        seed_cfg["report_path"] = str((seed_dir / "BASELINE_REPORT.md").relative_to(ROOT))
        tmp_cfg_path = seed_dir / "config.seed.yaml"
        tmp_cfg_path.write_text(yaml.safe_dump(seed_cfg, sort_keys=False), encoding="utf-8")

        cmd = [
            py,
            str(ROOT / "scripts" / "run_baselines.py"),
            "--baselines-config",
            str(tmp_cfg_path.relative_to(ROOT)),
            "--splits-config",
            args.splits_config,
        ]
        subprocess.run(cmd, cwd=str(ROOT), check=True)

        metrics_path = seed_dir / "baseline_metrics.csv"
        m = pd.read_csv(metrics_path)
        m["seed"] = seed
        all_rows.append(m)
        meta_path = seed_dir / "run_meta.json"
        per_seed_meta.append(
            json.loads(meta_path.read_text()) if meta_path.exists() else {"seed": seed}
        )

    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(out_root / "baseline_metrics_all_seeds.csv", index=False)

    key = (
        (combined["split"] == "test")
        & (combined["slice"] == "operating")
        & (combined["scope"] == "pooled")
    )
    sub = combined.loc[key].copy()
    group_cols = ["task", "model", "feature_set", "target"]
    agg = (
        sub.groupby(group_cols, dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n=("n", "first"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            WAPE_mean=("WAPE", "mean"),
            WAPE_std=("WAPE", "std"),
        )
        .reset_index()
    )
    agg.to_csv(out_root / "table_test_pooled_operating_multiseed.csv", index=False)

    tables_dir = resolve_path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    agg.to_csv(tables_dir / "table_classical_multiseed_test_pooled.csv", index=False)
    (tables_dir / "table_classical_multiseed_test_pooled.md").write_text(
        df_to_markdown(agg) + "\n", encoding="utf-8"
    )

    # Also refresh make_tables from seed_42 as canonical single-seed snapshot
    subprocess.run(
        [
            py,
            str(ROOT / "scripts" / "make_tables.py"),
            "--metrics",
            str((out_root / "seed_42" / "baseline_metrics.csv").relative_to(ROOT)),
            "--run-meta",
            str((out_root / "seed_42" / "run_meta.json").relative_to(ROOT)),
            "--out-dir",
            "results/tables",
        ],
        cwd=str(ROOT),
        check=True,
    )

    summary = {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "git_commit": git_commit_hash(),
        "config_hash": sha256_json(cfg),
        "outputs_dir": str(out_root),
        "per_seed_run_ids": [m.get("run_id") for m in per_seed_meta],
        "n_aggregated_rows": int(len(agg)),
        "note": "Classical multi-seed closeout. Mean±std over seeds for TEST pooled operating.",
    }
    (out_root / "multiseed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (tables_dir / "table_classical_multiseed_test_pooled.meta.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Classical Multi-Seed Baseline Report",
        "",
        f"Seeds: `{seeds}`",
        f"git: `{summary['git_commit']}`",
        "",
        "TEST pooled operating mean±std:",
        "",
        df_to_markdown(agg),
        "",
    ]
    resolve_path(cfg["report_path"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, **summary}, indent=2))


if __name__ == "__main__":
    main()
