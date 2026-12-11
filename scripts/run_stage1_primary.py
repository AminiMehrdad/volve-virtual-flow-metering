#!/usr/bin/env python3
"""Stage 1 fixed-hyperparameter training. Validation only. No PSO. No Test."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.model_images import PRIMARY_ARM, build_tensors, fit_imaging, load_panel_for_models
from src.models.bilstm import BiLSTMConfig, BiLSTMNet
from src.models.cnn import CNNConfig, CNN2DNet
from src.models.cnn2d_lstm import CNN2DLSTMConfig, CNN2DLSTMNet
from src.train.common_row_baselines import metrics_table, prediction_bundle
from src.train.stage1_primary import (
    _device,
    determinism_check,
    file_sha256,
    gpu_record,
    label_shuffle_control,
    overfit_batch,
    refuse_forbidden,
    train_all,
)
from src.utils.io import load_yaml, require_git_state, save_json
from src.utils.seeding import seed_everything


def _md_table(frame: pd.DataFrame, cols: list[str]) -> str:
    show = frame[cols].copy()
    for col in show.columns:
        if col not in {"model", "slice"}:
            show[col] = show[col].map(lambda v: f"{v:.4f}" if isinstance(v, float) else v)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in show.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *body])


def _markdown(table: pd.DataFrame, controls: dict, gpu: dict, train_n: int, val_n: int, provenance: dict) -> str:
    cols = ["model", "n", "R2", "MAE", "RMSE", "MASE", "skill_vs_persistence", "skill_vs_best_classical", "var_y"]
    lines = [
        "# Stage 1 validation — primary arm t0_core",
        "",
        "Fixed hyperparameters, seed 0, validation operating samples only. No PSO. No Test.",
        "Accepted as a smoke test. It is not a scientific claim.",
        "",
        f"git_commit: {provenance['git_commit']}",
        f"clean_tree: {provenance['clean_tree']}",
        f"Train samples: {train_n}. Validation samples: {val_n}.",
        "Skill vs the best classical baseline uses the model chosen by pooled validation MSE. "
        "On each well the denominator is that baseline's MSE on the same well. "
        "The macro row is the unweighted mean of the per-well values.",
        "",
        f"GPU: {gpu.get('name') or gpu.get('device')}",
        "",
        "## Pooled",
        "",
        _md_table(table[table["slice"] == "pooled"], cols),
        "",
        "## Macro average across wells",
        "",
        _md_table(table[table["slice"] == "macro"], cols),
        "",
        "## Per well",
        "",
        _md_table(table[~table["slice"].isin(["pooled", "macro"])], ["model", "slice", *cols[1:]]),
        "",
        "## Controls",
        "",
        "```json",
        json.dumps(controls, indent=2, default=str),
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    provenance = require_git_state()
    config = load_yaml("configs/stage1_primary_arm.yaml")
    refuse_forbidden(config)
    seed_everything(int(config["seed"]), deterministic=True)
    panel = load_panel_for_models()
    spec = fit_imaging(panel, PRIMARY_ARM)
    train = build_tensors(panel, spec, "train", target_mode="oil")
    val = build_tensors(panel, spec, "val", target_mode="oil")
    if len(train) != 5370 or len(val) != 628:
        raise SystemExit(
            f"Sample counts {len(train)}/{len(val)} do not match the locked reconciliation 5370/628"
        )

    side, seq, f = train.side, train.seq_len, train.sequence_vectors.shape[-1]
    from xgboost import XGBRegressor
    from src.utils.metrics import regression_metrics

    tree = XGBRegressor(
        n_estimators=80, max_depth=3, learning_rate=0.1, objective="reg:squarederror", random_state=0, n_jobs=1
    )
    tree.fit(train.tabular[:16], train.y_oil[:16])
    tree_r2 = regression_metrics(train.y_oil[:16], tree.predict(train.tabular[:16]))["R2"]
    if tree_r2 < 0.99:
        raise AssertionError(f"XGBoost overfit control failed: r2={tree_r2}")
    overfit = {
        "linear_xgb": {"r2": tree_r2},
        "cnn": overfit_batch(lambda: CNN2DNet(CNNConfig(side=side)), train.cnn_images, train.y_oil),
        "cnn2d_lstm": overfit_batch(
            lambda: CNN2DLSTMNet(CNN2DLSTMConfig(side=side, seq_len=seq)),
            train.sequence_images,
            train.y_oil,
            train.context_flags,
        ),
        "bilstm": overfit_batch(
            lambda: BiLSTMNet(BiLSTMConfig(n_features=f + 2, seq_len=seq)),
            np.concatenate([train.sequence_vectors, train.context_flags], axis=-1),
            train.y_oil,
        ),
    }
    shuffle = label_shuffle_control(train, val, config)
    determinism = determinism_check(train, val, config)
    started = time.perf_counter()
    trained = train_all(train, val, config)
    elapsed = time.perf_counter() - started

    predictions = prediction_bundle(train, val, panel, seed=int(config["seed"]))
    for name, result in trained.items():
        predictions[name] = result["predictions"]
    table = metrics_table(val, predictions)

    out = ROOT / config["outputs_dir"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "val_metrics.csv", index=False)
    device = _device(config)
    gpu = gpu_record(device)
    controls = {"overfit": overfit, "label_shuffle": shuffle, "determinism": determinism}
    meta = {
        "primary_arm": PRIMARY_ARM,
        "seed": int(config["seed"]),
        "git_commit": provenance["git_commit"],
        "clean_tree": provenance["clean_tree"],
        "config_sha256": file_sha256(str(ROOT / "configs" / "stage1_primary_arm.yaml")),
        "gpu": gpu,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "train_samples": len(train),
        "val_samples": len(val),
        "train_hash": train.content_hash(),
        "val_hash": val.content_hash(),
        "seconds_train_all": elapsed,
        "model_seconds": {name: result["seconds"] for name, result in trained.items()},
        "n_params": {name: result.get("n_params") for name, result in trained.items()},
        "linear_xgb_folds": trained["linear_xgb"]["fold_boundaries"],
        "controls": controls,
        "test_scored": False,
        "hpo": False,
    }
    save_json(meta, out / "run_meta.json")
    text = _markdown(table, controls, gpu, len(train), len(val), provenance)
    (out / "STAGE1_VALIDATION.md").write_text(text)
    print(text)
    print("wrote", out)


if __name__ == "__main__":
    main()
