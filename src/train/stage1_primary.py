"""
Stage-1 training for the predeclared primary arm.

Validation only. Fixed hyperparameters. One seed.
Refuses PSO, random search, Optuna, and any Test scoring.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.model_images import PRIMARY_ARM, ModelTensors
from src.models.bilstm import BiLSTMConfig, BiLSTMNet
from src.models.cnn import CNNConfig, CNN2DNet
from src.models.cnn2d_lstm import CNN2DLSTMConfig, CNN2DLSTMNet
from src.models.linear_xgb import LinearXGBConfig, LinearXGBoostLinear
from src.models.matched import matched_mlp, matched_unilstm, n_params
from src.utils.metrics import regression_metrics
from src.utils.seeding import seed_everything


class _Set(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, flags: Optional[np.ndarray] = None):
        self.x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
        self.y = torch.as_tensor(np.ascontiguousarray(y), dtype=torch.float32)
        self.flags = None if flags is None else torch.as_tensor(np.ascontiguousarray(flags), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        if self.flags is None:
            return self.x[idx], self.y[idx]
        return self.x[idx], self.flags[idx], self.y[idx]


def refuse_forbidden(config: Dict[str, Any]) -> None:
    if str(config.get("primary_arm")) != PRIMARY_ARM:
        raise AssertionError("Stage 1 trains only the predeclared primary arm t0_core")
    if config.get("test_scoring") is not False and str(config.get("test_scoring", "forbidden")) != "forbidden":
        raise AssertionError("Test scoring is forbidden")
    if str(config.get("hpo", "forbidden")) != "forbidden":
        raise AssertionError("HPO is forbidden in stage 1")
    blob = " ".join(str(v).lower() for v in config.values())
    for banned in ("pso", "optuna", "random_search"):
        if banned in blob:
            raise AssertionError(f"Stage 1 config mentions forbidden search method {banned}")


def _device(config: Dict[str, Any]) -> torch.device:
    if str(config.get("device", "cpu")).lower() == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_epoch(net, loader, optimizer, device) -> float:
    train = optimizer is not None
    net.train(train)
    total = 0.0
    n = 0
    for batch in loader:
        if len(batch) == 3:
            xb, fb, yb = batch
            fb = fb.to(device)
        else:
            xb, yb = batch
            fb = None
        xb = xb.to(device)
        yb = yb.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        pred = net(xb) if fb is None else net(xb, fb)
        loss = torch.mean((pred - yb) ** 2)
        if train:
            loss.backward()
            optimizer.step()
        total += float(loss.detach()) * len(yb)
        n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def predict_torch(net, x, device, flags=None, batch_size: int = 256) -> np.ndarray:
    net.eval()
    loader = DataLoader(_Set(x, np.zeros(len(x)), flags), batch_size=batch_size, shuffle=False)
    pieces = []
    for batch in loader:
        if len(batch) == 3:
            xb, fb, _ = batch
            pred = net(xb.to(device), fb.to(device))
        else:
            xb, _ = batch
            pred = net(xb.to(device))
        pieces.append(pred.detach().cpu().numpy())
    return np.concatenate(pieces) if pieces else np.zeros((0,))


def fit_torch(
    net: nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    config: Dict[str, Any],
    train_flags: Optional[np.ndarray] = None,
    val_flags: Optional[np.ndarray] = None,
    restore_best: bool = True,
    audit_x: Optional[np.ndarray] = None,
    audit_y: Optional[np.ndarray] = None,
    audit_flags: Optional[np.ndarray] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    device = _device(config)
    net = net.to(device)
    opt = torch.optim.Adam(
        net.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    train_loader = DataLoader(
        _Set(train_x, train_y, train_flags),
        batch_size=int(config["batch_size"]),
        shuffle=True,
    )
    val_loader = DataLoader(_Set(val_x, val_y, val_flags), batch_size=256, shuffle=False)
    audit_loader = None
    if audit_x is not None:
        audit_loader = DataLoader(
            _Set(audit_x, audit_y, audit_flags),
            batch_size=256,
            shuffle=False,
        )
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    patience = int(config.get("patience", 8))
    history = []
    for epoch in range(int(config["max_epochs"])):
        tr = _run_epoch(net, train_loader, opt, device)
        va = _run_epoch(net, val_loader, None, device)
        row = {"epoch": epoch + 1, "train_mse": tr, "val_mse": va}
        if audit_loader is not None:
            row["audit_mse"] = _run_epoch(net, audit_loader, None, device)
        history.append(row)
        if va + 1e-8 < best_val:
            best_val = va
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if patience and wait >= patience:
                break
    if restore_best and best_state is not None:
        net.load_state_dict(best_state)
    return net, {
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "history": history,
        "n_params": n_params(net),
    }


def overfit_batch(net_factory: Callable[[], nn.Module], x: np.ndarray, y: np.ndarray, flags=None) -> Dict[str, float]:
    net = net_factory()
    device = torch.device("cpu")
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    y16 = np.asarray(y[:16], dtype=np.float64)
    mu = float(y16.mean())
    sd = float(y16.std())
    if sd == 0:
        sd = 1.0
    xt = torch.as_tensor(x[:16], dtype=torch.float32, device=device)
    yt = torch.as_tensor((y16 - mu) / sd, dtype=torch.float32, device=device)
    ft = None if flags is None else torch.as_tensor(flags[:16], dtype=torch.float32, device=device)
    last = float("inf")
    for _ in range(3000):
        opt.zero_grad(set_to_none=True)
        pred = net(xt) if ft is None else net(xt, ft)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        if last < 1e-4:
            break
    # Standardized MSE equals 1-R² on these 16 labels. Production training does not scale y.
    r2 = 1.0 - last
    if not np.isfinite(r2) or r2 < 0.99:
        raise AssertionError(f"Overfit control failed: standardized_mse={last} r2={r2}")
    return {"standardized_mse": last, "r2": r2, "target_std": sd}


def shuffle_within_well(y: np.ndarray, wells: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.array(y, copy=True)
    for well in np.unique(wells):
        idx = np.where(wells == well)[0]
        out[idx] = rng.permutation(out[idx])
    return out


def label_shuffle_control(train: ModelTensors, val: ModelTensors, config: Dict[str, Any]) -> Dict[str, float]:
    shuffled = shuffle_within_well(train.y_oil, train.wells, seed=int(config["seed"]) + 17)
    net = CNN2DLSTMNet(CNN2DLSTMConfig(side=train.side, seq_len=train.seq_len))
    cfg = dict(config)
    cfg["max_epochs"] = min(15, int(config["max_epochs"]))
    net, info = fit_torch(
        net,
        train.sequence_images,
        shuffled,
        val.sequence_images,
        val.y_oil,
        cfg,
        train.context_flags,
        val.context_flags,
    )
    pred = predict_torch(net, val.sequence_images, _device(cfg), val.context_flags)
    metrics = regression_metrics(val.y_oil, pred, val.y_persist)
    if not np.isfinite(metrics["R2"]) or metrics["R2"] >= 0.15 or metrics["skill_vs_persistence"] >= 0.10:
        raise AssertionError(f"Label-shuffle control retained skill: {metrics}")
    metrics["epochs_ran"] = info["epochs_ran"]
    return {k: float(metrics[k]) if k != "n" else metrics[k] for k in ("R2", "skill_vs_persistence", "MAE", "n", "epochs_ran")}


def determinism_check(train: ModelTensors, val: ModelTensors, config: Dict[str, Any]) -> Dict[str, float]:
    preds = []
    cfg = dict(config)
    cfg["max_epochs"] = 2
    cfg["patience"] = 0
    for _ in range(2):
        seed_everything(int(config["seed"]), deterministic=True)
        net = CNN2DLSTMNet(CNN2DLSTMConfig(side=train.side, seq_len=train.seq_len))
        net, _ = fit_torch(
            net,
            train.sequence_images,
            train.y_oil,
            val.sequence_images,
            val.y_oil,
            cfg,
            train.context_flags,
            val.context_flags,
        )
        preds.append(predict_torch(net, val.sequence_images, _device(cfg), val.context_flags))
    delta = float(np.max(np.abs(preds[0] - preds[1])))
    if delta > 1e-5:
        raise AssertionError(f"Determinism check failed, max abs diff={delta}")
    return {"max_abs_diff": delta}


def build_models(train: ModelTensors) -> Dict[str, Any]:
    side = train.side
    seq = train.seq_len
    f = train.sequence_vectors.shape[-1]
    mlp, mlp_info = matched_mlp(f, side)
    uni, uni_info = matched_unilstm(f + 2, seq, side)
    return {
        "cnn": (CNN2DNet(CNNConfig(side=side)), "images", False, {"n_params": n_params(CNN2DNet(CNNConfig(side=side)))}),
        "cnn2d_lstm": (
            CNN2DLSTMNet(CNN2DLSTMConfig(side=side, seq_len=seq)),
            "sequences",
            True,
            {"n_params": n_params(CNN2DLSTMNet(CNN2DLSTMConfig(side=side, seq_len=seq)))},
        ),
        "bilstm": (
            BiLSTMNet(BiLSTMConfig(n_features=f + 2, seq_len=seq)),
            "vectors_plus_flags",
            False,
            {"n_params": n_params(BiLSTMNet(BiLSTMConfig(n_features=f + 2, seq_len=seq)))},
        ),
        "mlp_matched_to_cnn": (mlp, "tabular", False, mlp_info),
        "unilstm_matched_to_cnn2d_lstm": (uni, "vectors_plus_flags", False, uni_info),
    }


def _xy(batch: ModelTensors, kind: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if kind == "images":
        return batch.cnn_images, None
    if kind == "sequences":
        return batch.sequence_images, batch.context_flags
    if kind == "tabular":
        return batch.tabular, None
    if kind == "vectors_plus_flags":
        return np.concatenate([batch.sequence_vectors, batch.context_flags], axis=-1), None
    raise KeyError(kind)


def train_all(train: ModelTensors, val: ModelTensors, config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    if np.any(np.asarray(train.dates) > np.datetime64(config.get("train_end", "2015-03-31"))):
        raise AssertionError("Train samples extend past the locked train end")
    results = {}
    specs = build_models(train)
    # The factories above already instantiated one copy to count params. Rebuild inside the loop
    # from the stored module only once; do not share that module across a second fit.
    for name, (net, kind, uses_flag_arg, info) in specs.items():
        seed_everything(int(config["seed"]), deterministic=bool(config.get("deterministic", True)))
        x_tr, f_tr = _xy(train, kind)
        x_va, f_va = _xy(val, kind)
        flag_arg_tr = train.context_flags if uses_flag_arg else None
        flag_arg_va = val.context_flags if uses_flag_arg else None
        if kind == "sequences":
            x_tr, x_va = train.sequence_images, val.sequence_images
            f_tr = f_va = None
        started = time.perf_counter()
        net, fit_info = fit_torch(net, x_tr, train.y_oil, x_va, val.y_oil, config, flag_arg_tr, flag_arg_va)
        pred = predict_torch(net, x_va, _device(config), flag_arg_va)
        elapsed = time.perf_counter() - started
        results[name] = {
            "predictions": pred,
            "fit": {k: v for k, v in fit_info.items() if k != "history"},
            "history": fit_info["history"],
            "seconds": elapsed,
            "match": info,
            "n_params": n_params(net),
        }
    seed_everything(int(config["seed"]), deterministic=True)
    stack_cfg = config["linear_xgb"]
    stack = LinearXGBoostLinear(
        LinearXGBConfig(
            seed=int(stack_cfg["seed"]),
            n_estimators=int(stack_cfg["n_estimators"]),
            max_depth=int(stack_cfg["max_depth"]),
            learning_rate=float(stack_cfg["learning_rate"]),
            subsample=float(stack_cfg["subsample"]),
            colsample_bytree=float(stack_cfg["colsample_bytree"]),
            n_folds=int(stack_cfg["n_folds"]),
            first_cut_fraction=float(stack_cfg["first_cut_fraction"]),
        )
    )
    started = time.perf_counter()
    stack.fit(train.tabular, train.y_oil, dates=train.dates)
    pred = stack.predict(val.tabular)
    results["linear_xgb"] = {
        "predictions": pred,
        "seconds": time.perf_counter() - started,
        "fold_boundaries": [b.to_dict() for b in stack.fold_boundaries],
        "n_params": None,
        "architecture": stack.architecture_dict(),
    }
    return results


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def gpu_record(device: torch.device) -> Dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu", "name": None}
    return {
        "device": "cuda",
        "name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
    }
