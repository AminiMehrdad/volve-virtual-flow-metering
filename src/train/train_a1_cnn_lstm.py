"""
Task A1 CNN–LSTM training entry (validation-only evaluation).

Never loads or scores Test labels.
Smoke runs must set run_status=NON_PRODUCTION_SMOKE.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.a1_sequences import (
    TARGET_UNITS,
    A1SequenceBatch,
    A1SequenceSpec,
    build_a1_sequence_batch,
    fit_preprocessor_on_train,
    load_a1_panel,
    sequence_layout_dict,
    split_batch,
)
from src.features.physical_a1 import A1_BASE_SENSORS
from src.models.cnn_lstm import CNNLSTMConfig, CNNLSTMRegressor
from src.utils.integrity import make_run_id, sha256_file, sha256_json, verify_raw_manifest
from src.utils.io import git_commit_hash, project_root, resolve_path, save_json
from src.utils.seeding import make_generator, seed_everything


class _NumpySeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def _device_from_cfg(cfg: Dict[str, Any]) -> torch.device:
    pref = str(cfg.get("device", "cpu")).lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _assert_no_test_labels_used(batch: A1SequenceBatch) -> None:
    if np.any(batch.splits == "test"):
        raise AssertionError("Test-split sequences must not enter A1 train/smoke path")


def _val_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Validation diagnostics only — not final experiment claims."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mse = float(np.mean(err**2)) if len(y_true) else float("nan")
    mae = float(np.mean(np.abs(err))) if len(y_true) else float("nan")
    var = float(np.var(y_true)) if len(y_true) else float("nan")
    r2 = float("nan") if not len(y_true) or var == 0 else float(1.0 - mse / var)
    return {"n": int(len(y_true)), "MAE": mae, "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2}


@torch.no_grad()
def _predict(net: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    net.eval()
    ys: List[np.ndarray] = []
    ps: List[np.ndarray] = []
    for xb, yb in loader:
        xb = xb.to(device)
        pred = net(xb).detach().cpu().numpy()
        ps.append(pred)
        ys.append(yb.numpy())
    if not ys:
        return np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)
    return np.concatenate(ys), np.concatenate(ps)


def train_a1_cnn_lstm(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train on train split only; evaluate on validation only.
    Writes artifacts under results/runs/<run_id>/.
    """
    run_status = str(config.get("run_status", "NON_PRODUCTION_SMOKE"))
    if run_status not in {"NON_PRODUCTION_SMOKE", "DEVELOPMENT"}:
        # Production status reserved for future H200 campaigns / Test-once entrypoints
        raise ValueError(
            f"Unsupported run_status={run_status!r}. "
            "This entrypoint is for NON_PRODUCTION_SMOKE / DEVELOPMENT only "
            "(no Test scoring)."
        )

    seed = int(config.get("seed", 0))
    seed_everything(seed, deterministic=bool(config.get("deterministic", True)))

    feature_cols = list(config.get("feature_cols", A1_BASE_SENSORS))
    seq_len = int(config.get("seq_len", 10))
    epochs = int(config.get("epochs", 2))
    batch_size = int(config.get("batch_size", 32))
    lr = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    early_stopping_patience = int(config.get("early_stopping_patience", 0) or 0)
    min_delta = float(config.get("early_stopping_min_delta", 0.0))

    spec = A1SequenceSpec(
        feature_cols=feature_cols,
        seq_len=seq_len,
        splits_allowed=("train", "val"),
    )

    # Data — do not require test rows; allow them in frame but never use as prediction days
    df = load_a1_panel(
        processed_csv=config.get("processed_data", "data/processed/daily_with_split.csv"),
        splits_yaml=config.get("split_config", "configs/splits.yaml"),
        allow_test_rows_in_frame=True,
    )
    # Explicitly drop test rows from the working frame so labels cannot be scored
    df_tv = df[df["split"].isin(["train", "val"])].copy()
    if (df_tv["split"] == "test").any():
        raise AssertionError("test rows leaked into train/val frame")

    prep = fit_preprocessor_on_train(df_tv, feature_cols)
    full_batch = build_a1_sequence_batch(df_tv, spec, preprocessor=prep)
    _assert_no_test_labels_used(full_batch)
    train_batch = split_batch(full_batch, "train")
    val_batch = split_batch(full_batch, "val")
    if len(train_batch) == 0:
        raise RuntimeError("No training sequences constructed")
    if len(val_batch) == 0:
        raise RuntimeError("No validation sequences constructed")

    device = _device_from_cfg(config)
    model_cfg = CNNLSTMConfig(
        n_features=len(feature_cols),
        seq_len=seq_len,
        n_filters_l1=int(config.get("n_filters_l1", 16)),
        n_filters_l2=int(config.get("n_filters_l2", 32)),
        kernel_size=int(config.get("kernel_size", 3)),
        lstm_units=int(config.get("lstm_units", 64)),
        lstm_layers=int(config.get("lstm_layers", 1)),
        lstm_dropout=float(config.get("lstm_dropout", 0.0)),
        dense_units=int(config.get("dense_units", 32)),
        architecture_name=str(config.get("architecture_name", "A1_CNN1D_LSTM_v1")),
    )
    regressor = CNNLSTMRegressor(model_cfg)
    net = regressor.build().to(device)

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

    loss_name = str(config.get("loss", "mse")).lower()
    if loss_name != "mse":
        raise ValueError(f"Only mse loss supported in this path, got {loss_name}")
    criterion = nn.MSELoss()
    opt_name = str(config.get("optimizer", "adam")).lower()
    if opt_name != "adam":
        raise ValueError(f"Only adam optimizer supported in this path, got {opt_name}")
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    run_id = config.get("run_id") or make_run_id(config, seed=seed)
    out_root = resolve_path(config.get("results_dir", "results/runs"))
    run_dir = out_root / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improve = 0
    stopped_early = False

    if config.get("resume_checkpoint"):
        resume_path = resolve_path(config["resume_checkpoint"])
        try:
            blob = torch.load(resume_path, map_location=device, weights_only=False)
        except TypeError:
            blob = torch.load(resume_path, map_location=device)
        net.load_state_dict(blob["model_state"])
        optimizer.load_state_dict(blob["optimizer_state"])
        start_epoch = int(blob.get("epoch", 0)) + 1
        history = list(blob.get("history", []))
        best_val = float(blob.get("best_val_loss", best_val))
        best_epoch = int(blob.get("best_epoch", best_epoch))

    completed_epochs = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        net.train()
        total_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = net(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            bs = int(xb.size(0))
            total_loss += float(loss.item()) * bs
            n_seen += bs
        train_loss = total_loss / max(n_seen, 1)

        y_true, y_pred = _predict(net, val_loader, device)
        val_loss = float(np.mean((y_pred - y_true) ** 2)) if len(y_true) else float("nan")
        vm = _val_metrics(y_true, y_pred)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_MAE": vm["MAE"],
            "val_RMSE": vm["RMSE"],
            "val_R2": vm["R2"],
            "val_n": vm["n"],
        }
        history.append(row)
        completed_epochs = epoch
        improved = val_loss < (best_val - min_delta)
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state": net.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                "history": history,
                "config": config,
                "architecture": regressor.architecture_dict(),
            },
            ckpt_path,
        )

        if early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience:
            stopped_early = True
            break

    if best_state is not None:
        net.load_state_dict(best_state)

    # Final val diagnostics (NOT a production result table)
    y_true, y_pred = _predict(net, val_loader, device)
    val_summary = _val_metrics(y_true, y_pred)
    val_summary["note"] = (
        "VALIDATION diagnostics only for smoke/path check. "
        "NOT a final experiment claim. NOT comparable to fabricated manuscript metrics."
    )

    # Hashes / versions
    raw_verify = verify_raw_manifest()
    processed_path = resolve_path(config.get("processed_data", "data/processed/daily_with_split.csv"))
    processed_hash = sha256_file(processed_path)
    meta_path = resolve_path("data/processed/metadata.json")
    processed_content_hash = None
    if meta_path.exists():
        processed_content_hash = json.loads(meta_path.read_text()).get("processed_content_hash")

    arch = regressor.architecture_dict()
    feature_manifest = {
        "task": "A1",
        "feature_set": config.get("feature_set_name", "A1_base_sensors"),
        "feature_cols": feature_cols,
        "forbidden_excluded": [
            "BORE_OIL_VOL",
            "BORE_GAS_VOL",
            "BORE_WAT_VOL",
            "oil lags",
            "well one-hot",
        ],
        "target_col": train_batch.target_col,
        "target_units": TARGET_UNITS,
        "n_features": len(feature_cols),
    }
    seq_layout = sequence_layout_dict(spec)
    seq_layout["n_train_sequences"] = len(train_batch)
    seq_layout["n_val_sequences"] = len(val_batch)
    seq_layout["test_sequences_used"] = 0
    seq_layout["test_labels_accessed"] = False

    run_meta = {
        "run_id": run_id,
        "run_status": run_status,
        "task": "A1",
        "task_description": "Physical-sensor virtual flow metering (same-day oil volume)",
        "architecture_name": arch["architecture_name"],
        "architecture_params": arch["params"],
        "feature_list": feature_cols,
        "target_definition": {
            "column": train_batch.target_col,
            "units": TARGET_UNITS,
            "alignment": "final_day_of_window",
        },
        "split_identifier": "C_73_9_18",
        "sequence_length": seq_len,
        "preprocessing": {
            "impute": "within_well_ffill_then_train_median",
            "scaler": "StandardScaler_fit_train_operating_only",
            "fit_on": "train",
            "applied_to": ["train", "val"],
            "state": prep.state_dict(),
        },
        "seed": seed,
        "epoch_count": epochs,
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": min_delta,
        "stopped_early": stopped_early,
        "batch_size": batch_size,
        "learning_rate": lr,
        "optimizer": opt_name,
        "loss": loss_name,
        "training_window_policy": config.get(
            "training_window_policy", "all_eligible_observed_row_windows"
        ),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": str(device),
        "git_commit": git_commit_hash(),
        "config_hash": sha256_json(config),
        "data_manifest": {
            "raw_verify_ok": raw_verify["ok"],
            "raw_files": raw_verify["files"],
            "processed_csv": str(processed_path.relative_to(project_root())),
            "processed_file_sha256": processed_hash,
            "processed_content_hash": processed_content_hash,
        },
        "n_train_sequences": len(train_batch),
        "n_val_sequences": len(val_batch),
        "test_labels_accessed": False,
        "validation_metrics_smoke_only": val_summary,
        "disclaimer": (
            "NON_PRODUCTION / path-validation artifacts. "
            "Do not treat validation metrics as manuscript results. "
            "Fabricated historical manuscript R² values must not be targeted."
        ),
    }

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(run_dir / "training_history.csv", index=False)
    save_json(arch, run_dir / "architecture.json")
    save_json(run_meta, run_dir / "run_meta.json")
    save_json(feature_manifest, run_dir / "feature_manifest.json")
    save_json(seq_layout, run_dir / "sequence_layout.json")
    save_json(config, run_dir / "config.snapshot.json")

    smoke_summary = {
        "run_id": run_id,
        "run_status": run_status,
        "completed_epochs": completed_epochs,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "device_used": str(device),
        "n_train_sequences": len(train_batch),
        "n_val_sequences": len(val_batch),
        "test_labels_accessed": False,
        "checkpoint": str(ckpt_path.relative_to(project_root())),
        "best_val_loss": best_val,
        "validation_metrics_are_not_final_results": True,
        "fabricated_manuscript_metrics_not_used": True,
    }
    save_json(smoke_summary, run_dir / "smoke_test_summary.json")

    # Persist best weights into final checkpoint
    torch.save(
        {
            "epoch": completed_epochs,
            "best_epoch": best_epoch,
            "model_state": net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val,
            "history": history,
            "config": config,
            "architecture": arch,
            "run_status": run_status,
            "stopped_early": stopped_early,
        },
        ckpt_path,
    )

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "run_meta": run_meta,
        "smoke_summary": smoke_summary,
    }
