#!/usr/bin/env python3
"""Stage 0. Reconcile sample counts. Does not train and does not score Test."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.model_images import (
    PRIMARY_ARM,
    build_tensors,
    fit_imaging,
    load_panel_for_models,
    reconciliation_tables,
)
from src.train.common_row_baselines import metrics_table, prediction_bundle
from src.utils.io import load_yaml, save_json


def main() -> None:
    cfg = load_yaml("configs/model_inputs.yaml")
    if cfg["primary_arm"] != PRIMARY_ARM:
        raise SystemExit(f"Refusing to run: primary_arm must stay {PRIMARY_ARM}")
    panel = load_panel_for_models()
    recon, drops, fractions = reconciliation_tables(panel)
    out = ROOT / "outputs" / "model_inputs"
    out.mkdir(parents=True, exist_ok=True)
    recon.to_csv(out / "RECONCILIATION.csv", index=False)
    drops.to_csv(out / "PROVENANCE.csv", index=False)
    fractions.to_csv(out / "shutin_window_fraction.csv", index=False)

    spec = fit_imaging(panel, PRIMARY_ARM)
    train = build_tensors(panel, spec, "train", target_mode="oil")
    val = build_tensors(panel, spec, "val", target_mode="oil")
    # Counts only. Targets are not written.
    test_counts = (
        recon[(recon.WELL_BORE_CODE != "ALL") & (recon.split == "test")][["WELL_BORE_CODE", "n_rows", "n_samples"]]
        .copy()
    )
    test_counts.to_csv(out / "test_sample_counts.csv", index=False)
    preds = prediction_bundle(train, val, panel, seed=0)
    table = metrics_table(val, preds)
    table.to_csv(out / "baseline_common_val_rows.csv", index=False)
    save_json(
        {
            "primary_arm": PRIMARY_ARM,
            "train_samples": len(train),
            "val_samples": len(val),
            "train_hash": train.content_hash(),
            "val_hash": val.content_hash(),
            "test_sample_counts": test_counts.to_dict(orient="records"),
            "test_labels_written": False,
            "test_metrics_written": False,
        },
        out / "stage0_summary.json",
    )
    print(recon[recon.WELL_BORE_CODE == "ALL"].to_string(index=False))
    print(fractions.to_string(index=False))
    print("test sample counts")
    print(test_counts.to_string(index=False))
    print("val baselines (pooled)")
    print(table[table["slice"] == "pooled"][["model", "n", "R2", "MAE", "RMSE", "MASE", "var_y"]].to_string(index=False))


if __name__ == "__main__":
    main()
