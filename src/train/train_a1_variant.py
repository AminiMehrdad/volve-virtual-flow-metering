"""
Flexible A1 sequence trainer for ablations / multi-seed / LOWO.

Still NEVER scores Test. Validation metrics only.
"""

from __future__ import annotations

import json
import platform
import sys
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.a1_sequences import (
    TARGET_UNITS,
    A1SequenceSpec,
    build_a1_sequence_batch,
    fit_preprocessor_on_train,
    load_a1_panel,
    sequence_layout_dict,
    split_batch,
)
from src.models.a1_ablation_nets import build_a1_net
from src.utils.integrity import make_run_id, sha256_file, sha256_json, verify_raw_manifest
from src.utils.io import git_commit_hash, project_root, resolve_path, save_json
from src.utils.metrics import regression_metrics
from src.utils.seeding import make_generator, seed_everything


class _NumpySeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


@torch.no_grad()
def _predict(net: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    net.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for xb, yb in loader:
        pred = net(xb.to(device)).detach().cpu().numpy()
        ps.append(pred)
        ys.append(yb.numpy())
    if not ys:
        return np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)
    return np.concatenate(ys), np.concatenate(ps)


def train_a1_variant(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = deepcopy(config)
    run_status = str(cfg.get("run_status", "DEVELOPMENT"))
    if run_status not in {"NON_PRODUCTION_SMOKE", "DEVELOPMENT"}:
        raise ValueError(f"Unsupported run_status={run_status}")

    seed = int(cfg.get("seed", 0))
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", True)))
    feature_cols = list(cfg["feature_cols"])
    if cfg.get("drop_on_stream_hrs"):
        feature_cols = [c for c in feature_cols if c != "ON_STREAM_HRS"]
        if not feature_cols:
            raise ValueError("No features left after dropping ON_STREAM_HRS")

    seq_len = int(cfg.get("seq_len", 10))
    epochs = int(cfg.get("epochs", 20))
    batch_size = int(cfg.get("batch_size", 64))
    lr = float(cfg.get("learning_rate", 1e-3))
    patience = int(cfg.get("early_stopping_patience", 0) or 0)
    holdout_well = cfg.get("holdout_well")  # LOWO: exclude this well from train

    df = load_a1_panel(
        processed_csv=cfg.get("processed_data", "data/processed/daily_with_split.csv"),
        splits_yaml=cfg.get("split_config", "configs/splits.yaml"),
        allow_test_rows_in_frame=True,
    )
    df_tv = df[df["split"].isin(["train", "val"])].copy()
    if holdout_well:
        # Fit prep on train rows excluding holdout well (no well one-hot in A1).
        df_fit = df_tv[
            (df_tv["split"] == "train") & (df_tv["WELL_BORE_CODE"] != holdout_well)
        ].copy()
        if df_fit.empty:
            raise RuntimeError(f"No train rows after holding out {holdout_well}")
        from src.data.a1_sequences import A1SequencePreprocessor

        fit_rows = df_fit
        if "is_operating" in fit_rows.columns:
            op = fit_rows[fit_rows["is_operating"] == True]  # noqa: E712
            if len(op):
                fit_rows = op
        prep = A1SequencePreprocessor(feature_cols=feature_cols).fit(fit_rows)
    else:
        prep = fit_preprocessor_on_train(df_tv, feature_cols)

    spec = A1SequenceSpec(feature_cols=feature_cols, seq_len=seq_len, splits_allowed=("train", "val"))
    full = build_a1_sequence_batch(df_tv, spec, preprocessor=prep)
    if np.any(full.splits == "test"):
        raise AssertionError("Test sequences must not enter variant trainer")

    train_batch = split_batch(full, "train")
    val_batch = split_batch(full, "val")
    if holdout_well:
        tr_mask = train_batch.wells != holdout_well
        va_mask = val_batch.wells == holdout_well
        train_batch = type(train_batch)(
            X=train_batch.X[tr_mask],
            y=train_batch.y[tr_mask],
            wells=train_batch.wells[tr_mask],
            dates=train_batch.dates[tr_mask],
            splits=train_batch.splits[tr_mask],
            feature_cols=train_batch.feature_cols,
            seq_len=train_batch.seq_len,
            target_col=train_batch.target_col,
        )
        val_batch = type(val_batch)(
            X=val_batch.X[va_mask],
            y=val_batch.y[va_mask],
            wells=val_batch.wells[va_mask],
            dates=val_batch.dates[va_mask],
            splits=val_batch.splits[va_mask],
            feature_cols=val_batch.feature_cols,
            seq_len=val_batch.seq_len,
            target_col=val_batch.target_col,
        )
    if len(train_batch) == 0 or len(val_batch) == 0:
        raise RuntimeError(
            f"Empty train/val after filters (holdout={holdout_well}, n_tr={len(train_batch)}, n_va={len(val_batch)})"
        )

    device = torch.device(
        "cuda" if str(cfg.get("device", "cpu")) == "cuda" and torch.cuda.is_available() else "cpu"
    )
    arch_name = str(cfg.get("architecture_name", "A1_CNN1D_LSTM_v1"))
    net = build_a1_net(
        arch_name,
        {
            "n_features": len(feature_cols),
            "seq_len": seq_len,
            "n_filters_l1": cfg.get("n_filters_l1", 16),
            "n_filters_l2": cfg.get("n_filters_l2", 32),
            "kernel_size": cfg.get("kernel_size", 3),
            "lstm_units": cfg.get("lstm_units", 64),
            "lstm_layers": cfg.get("lstm_layers", 1),
            "lstm_dropout": cfg.get("lstm_dropout", 0.0),
            "dense_units": cfg.get("dense_units", 32),
        },
    ).to(device)
    n_trainable_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))

    g = make_generator(seed)
    train_loader = DataLoader(
        _NumpySeqDataset(train_batch.X, train_batch.y),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        _NumpySeqDataset(val_batch.X, val_batch.y),
        batch_size=batch_size,
        shuffle=False,
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0)))
    loss_fn = nn.MSELoss()

    run_id = cfg.get("run_id") or make_run_id(cfg, seed=seed)
    run_dir = resolve_path(cfg.get("results_dir", "results/runs")) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    completed = 0
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * int(xb.size(0))
            n += int(xb.size(0))
        y_true, y_pred = _predict(net, val_loader, device)
        val_loss = float(np.mean((y_pred - y_true) ** 2))
        vm = regression_metrics(y_true, y_pred)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(n, 1),
                "val_loss": val_loss,
                "val_MAE": vm["MAE"],
                "val_RMSE": vm["RMSE"],
                "val_R2": vm["R2"],
                "val_WAPE": vm["WAPE"],
                "val_n": vm["n"],
            }
        )
        completed = epoch
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if patience > 0 and bad >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    y_true, y_pred = _predict(net, val_loader, device)
    metrics = regression_metrics(y_true, y_pred)
    per_well = []
    for w in sorted(set(val_batch.wells.tolist())):
        m = val_batch.wells == w
        mw = regression_metrics(y_true[m], y_pred[m])
        per_well.append({"well": w, **mw})

    stopped_early = bool(patience > 0 and completed < epochs)
    torch.save(
        {
            "model_state": net.state_dict(),
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "config": cfg,
            "architecture_name": arch_name,
            "n_trainable_params": n_trainable_params,
        },
        run_dir / "checkpoint.pt",
    )
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    save_json(
        {
            "architecture_name": arch_name,
            "n_trainable_params": n_trainable_params,
            "n_features": len(feature_cols),
            "seq_len": seq_len,
            "hparams": {
                "n_filters_l1": cfg.get("n_filters_l1"),
                "n_filters_l2": cfg.get("n_filters_l2"),
                "kernel_size": cfg.get("kernel_size"),
                "lstm_units": cfg.get("lstm_units"),
                "lstm_layers": cfg.get("lstm_layers"),
                "lstm_dropout": cfg.get("lstm_dropout"),
                "dense_units": cfg.get("dense_units"),
            },
        },
        run_dir / "architecture.json",
    )

    run_meta = {
        "run_id": run_id,
        "run_status": run_status,
        "architecture_name": arch_name,
        "feature_cols": feature_cols,
        "drop_on_stream_hrs": bool(cfg.get("drop_on_stream_hrs", False)),
        "holdout_well": holdout_well,
        "seed": seed,
        "completed_epochs": completed,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "best_val_loss": best_val,
        "n_trainable_params": n_trainable_params,
        "n_train_sequences": len(train_batch),
        "n_val_sequences": len(val_batch),
        "validation_metrics": metrics,
        "per_well_validation": per_well,
        "test_labels_accessed": False,
        "git_commit": git_commit_hash(),
        "config_hash": sha256_json(cfg),
        "torch_version": torch.__version__,
        "device_used": str(device),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "raw_verify_ok": verify_raw_manifest()["ok"],
        "processed_sha256": sha256_file(
            resolve_path(cfg.get("processed_data", "data/processed/daily_with_split.csv"))
        ),
        "sequence_layout": sequence_layout_dict(spec),
        "target_units": TARGET_UNITS,
        "disclaimer": "VALIDATION only. Not Test. Not fabricated manuscript metrics.",
    }
    save_json(run_meta, run_dir / "run_meta.json")
    save_json(cfg, run_dir / "config.snapshot.json")
    return {"run_id": run_id, "run_dir": str(run_dir), "run_meta": run_meta}
