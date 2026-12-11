"""Stage 2 fitting. Q1 uses the Stage 1b epoch protocol. Q2 uses a fixed 15-epoch budget."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.data.stage2_sets import SetBatch, design_matrix
from src.models.stage2_nets import build_network, forward_rows
from src.train.metric_policy import (
    block_bootstrap_mean_ci,
    choose_lowest,
    format_skill,
    macro_wape,
    paired_abs_diff,
    per_well_scores,
    r2_score,
    skill,
    wape,
)
from src.train.stage1b import chronological_masks, fold_slices
from src.utils.seeding import seed_everything

XGB_GRID = [
    {"n_estimators": n, "max_depth": depth, "learning_rate": lr, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1}
    for n in (100, 200)
    for depth in (3, 4)
    for lr in (0.05, 0.1)
]
RIDGE_ALPHAS = (0.1, 1.0, 10.0)
Q1_NETWORKS = (
    "cnn",
    "cnn2d_lstm",
    "bilstm",
    "mlp_matched_to_cnn",
    "unilstm_matched_to_cnn2d_lstm",
)


def device_of(config: dict) -> torch.device:
    if str(config.get("device", "cpu")) == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _xgb(params: dict, seed: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        min_child_weight=int(params.get("min_child_weight", 1)),
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=1,
    )


def _mse(y, pred) -> float:
    err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    return float(np.mean(err**2))


def predict_network(net, batch: SetBatch, device, index=None) -> np.ndarray:
    net.eval()
    if index is None:
        index = np.arange(len(batch))
    index = np.asarray(index)
    pieces = []
    with torch.no_grad():
        for start in range(0, len(index), 256):
            pieces.append(forward_rows(net, batch, index[start : start + 256], device).detach().cpu().numpy())
    return np.concatenate(pieces) if pieces else np.zeros((0,))


def fit_indexed(net, batch, y, train_index, config, seed, monitor_index=None, restore_best: bool = False):
    """Train on train_index. If restore_best, keep the weights with the lowest monitor MSE."""
    seed_everything(int(seed), deterministic=True)
    device = device_of(config)
    net = net.to(device)
    opt = torch.optim.Adam(
        net.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    y = np.asarray(y, dtype=np.float64)
    train_index = np.asarray(train_index)
    rng = np.random.default_rng(int(seed))
    best_state, best_val, best_epoch, wait = None, float("inf"), 0, 0
    patience = int(config.get("patience", 0))
    history = []
    for epoch in range(int(config["max_epochs"])):
        net.train()
        order = rng.permutation(train_index)
        step = int(config["batch_size"])
        for start in range(0, len(order), step):
            ix = order[start : start + step]
            opt.zero_grad(set_to_none=True)
            pred = forward_rows(net, batch, ix, device)
            target = torch.as_tensor(y[ix], dtype=torch.float32, device=device)
            loss = torch.mean((pred - target) ** 2)
            loss.backward()
            opt.step()
        row = {"epoch": epoch + 1}
        if monitor_index is not None and len(monitor_index):
            held = predict_network(net, batch, device, monitor_index)
            row["monitor_mse"] = _mse(y[np.asarray(monitor_index)], held)
            if row["monitor_mse"] + 1e-8 < best_val:
                best_val = row["monitor_mse"]
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
        history.append(row)
        if patience and wait >= patience:
            break
    if restore_best and best_state is not None:
        net.load_state_dict(best_state)
    return net, {"history": history, "best_epoch": int(best_epoch), "epochs_ran": len(history)}


def run_q1_network(name: str, train: SetBatch, val: SetBatch, config: dict, seed: int, test: Optional[SetBatch] = None) -> dict:
    fit_mask, hold_mask, info = chronological_masks(train.dates, float(config["holdout_fraction"]))
    selected, selection = fit_indexed(
        build_network(name, train),
        train,
        train.y,
        np.flatnonzero(fit_mask),
        config,
        seed,
        monitor_index=np.flatnonzero(hold_mask),
        restore_best=True,
    )
    epochs = max(1, int(selection["best_epoch"]))
    refit_cfg = dict(config)
    refit_cfg["max_epochs"] = epochs
    refit_cfg["patience"] = 0
    refit, refit_info = fit_indexed(
        build_network(name, train),
        train,
        train.y,
        np.arange(len(train)),
        refit_cfg,
        seed,
        monitor_index=None,
        restore_best=False,
    )
    del selected
    device = device_of(config)
    scored = {
        "predictions": predict_network(refit, val, device),
        "train_predictions": predict_network(refit, train, device),
        "best_epoch": epochs,
        "selection_epochs_ran": int(selection["epochs_ran"]),
        "refit_epochs_ran": int(refit_info["epochs_ran"]),
        "holdout": info,
    }
    if test is not None:
        scored["test_predictions"] = predict_network(refit, test, device)
    return scored


def run_plain(name: str, train: SetBatch, y, index, config: dict, seed: int, hp: Optional[dict] = None):
    net, info = fit_indexed(
        build_network(name, train, **(hp or {})),
        train,
        y,
        np.asarray(index),
        config,
        seed,
        monitor_index=None,
        restore_best=False,
    )
    return net, info


def fold_mean(scores: Sequence[float]) -> float:
    return float(np.mean(list(scores)))


def _fold_scores(train: SetBatch, predict_on_fold) -> List[float]:
    scores = []
    for fold in fold_slices(train.dates, n_folds=4, first_cut_fraction=0.40):
        pred = predict_on_fold(fold)
        scores.append(macro_wape(train.y[fold["pred_mask"]], pred, train.wells[fold["pred_mask"]]))
    return scores


def choose_tree_grid(train: SetBatch) -> dict:
    x = design_matrix(train)
    y = train.y
    cells = []
    for params in XGB_GRID:
        def predict_on_fold(fold, params=params):
            model = _xgb(params, 0)
            model.fit(x[fold["train_mask"]], y[fold["train_mask"]])
            return model.predict(x[fold["pred_mask"]])

        scores = _fold_scores(train, predict_on_fold)
        cells.append((fold_mean(scores), int(params["n_estimators"]), int(params["max_depth"]), float(params["learning_rate"]), params, scores))
    cells.sort()
    best = cells[0]
    alphas = []
    for alpha in RIDGE_ALPHAS:
        def predict_on_fold(fold, alpha=alpha):
            model = Ridge(alpha=float(alpha))
            model.fit(x[fold["train_mask"]], y[fold["train_mask"]])
            return model.predict(x[fold["pred_mask"]])

        scores = _fold_scores(train, predict_on_fold)
        alphas.append((fold_mean(scores), float(alpha), scores))
    alphas.sort()
    return {
        "xgboost": {"params": best[4], "fold_wapes": best[5], "fold_mean": best[0]},
        "ridge": {"alpha": alphas[0][1], "fold_wapes": alphas[0][2], "fold_mean": alphas[0][0]},
    }


def choose_reference(named_fold_wapes: Dict[str, Sequence[float]]) -> tuple:
    """Lowest fold-mean macro WAPE. Tie order is persistence, set-specific, ridge, xgboost."""
    order = [name for name in ("persistence", "oil_gas_ratio", "ma7", "ridge", "xgboost") if name in named_fold_wapes]
    return choose_lowest(named_fold_wapes, order)


def refit_reference(name: str, train: SetBatch, val: SetBatch, choice: dict, fixed_val: Dict[str, np.ndarray]) -> np.ndarray:
    if name in fixed_val:
        return np.asarray(fixed_val[name], dtype=float)
    x_train = design_matrix(train)
    x_val = design_matrix(val)
    if name == "ridge":
        model = Ridge(alpha=float(choice["ridge"]["alpha"]))
    elif name == "xgboost":
        model = _xgb(choice["xgboost"]["params"], 0)
    else:
        raise KeyError(name)
    model.fit(x_train, train.y)
    return np.asarray(model.predict(x_val), dtype=float).ravel()


def summarize_prediction(y, pred, wells, dates, reference, block_length=14, n_resamples=1000, seed=0) -> dict:
    rows = per_well_scores(y, pred, wells)
    wapes = [row["WAPE"] for row in rows]
    r2s = [row["R2"] for row in rows]
    paired = paired_abs_diff(y, pred, reference)
    ci = block_bootstrap_mean_ci(paired, wells, dates, block_length, n_resamples, seed)
    return {
        "per_well": rows,
        "macro_wape": float(np.mean(wapes)),
        "median_wape": float(np.median(wapes)),
        "macro_r2": float(np.mean(r2s)),
        "median_r2": float(np.median(r2s)),
        "pooled_mae": float(np.mean(np.abs(np.asarray(pred) - np.asarray(y)))),
        "pooled_wape": wape(y, pred),
        "pooled_r2": r2_score(y, pred),
        "paired": ci,
        "skill_macro": format_skill(skill(float(np.mean(wapes)), macro_wape(y, reference, wells))),
    }
