"""Stage 1b training protocol. Early stopping uses a chronological train holdout."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.model_images import FrozenImaging, ModelTensors
from src.models.bilstm import BiLSTMConfig, BiLSTMNet
from src.models.cnn import CNNConfig, CNN2DNet
from src.models.cnn2d_lstm import CNN2DLSTMConfig, CNN2DLSTMNet
from src.models.linear_xgb import LinearXGBConfig, LinearXGBoostLinear
from src.models.matched import VectorMLP, UniLSTM, matched_mlp, matched_unilstm
from src.train.stage1_primary import _device, _xy, fit_torch, predict_torch
from src.utils.seeding import seed_everything

NETWORKS = (
    "cnn",
    "cnn2d_lstm",
    "bilstm",
    "mlp_matched_to_cnn",
    "unilstm_matched_to_cnn2d_lstm",
)
_WIDTHS: Dict[tuple, int] = {}


def subset_tensors(batch: ModelTensors, mask) -> ModelTensors:
    mask = np.asarray(mask, dtype=bool)
    values = {}
    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name)
        if isinstance(value, np.ndarray) and value.shape[:1] == (len(batch),):
            values[field.name] = value[mask]
        else:
            values[field.name] = value
    return ModelTensors(**values)


def chronological_masks(dates, fraction: float = 0.10) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Last `fraction` of unique dates is the holdout. Earlier dates are the fit set."""
    stamps = pd.to_datetime(np.asarray(dates)).to_numpy(dtype="datetime64[ns]")
    unique = np.unique(stamps)
    if len(unique) < 2:
        raise RuntimeError("A chronological holdout needs at least two distinct dates")
    n_hold = max(1, int(np.floor(float(fraction) * len(unique))))
    n_hold = min(n_hold, len(unique) - 1)
    hold_dates = unique[-n_hold:]
    hold = np.isin(stamps, hold_dates)
    fit = ~hold
    info = {
        "n_fit_dates": int(len(unique) - n_hold),
        "n_hold_dates": int(n_hold),
        "fit_date_max": str(pd.Timestamp(unique[-n_hold - 1]).date()),
        "hold_date_min": str(pd.Timestamp(unique[-n_hold]).date()),
        "hold_date_max": str(pd.Timestamp(unique[-1]).date()),
    }
    return fit, hold, info


def fold_slices(dates, n_folds: int = 4, first_cut_fraction: float = 0.40) -> List[dict]:
    """Same expanding date cuts as the linear+XGBoost stack. Prediction dates are strictly later."""
    helper = LinearXGBoostLinear(LinearXGBConfig(n_folds=n_folds, first_cut_fraction=first_cut_fraction))
    stamps = pd.to_datetime(np.asarray(dates)).to_numpy(dtype="datetime64[ns]")
    unique = np.unique(stamps)
    cuts = helper._date_cuts(unique)
    folds = []
    for fold, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        train_dates = unique[:left]
        pred_dates = unique[left:right]
        folds.append(
            {
                "fold": fold,
                "train_mask": np.isin(stamps, train_dates),
                "pred_mask": np.isin(stamps, pred_dates),
                "train_date_max": str(pd.Timestamp(train_dates[-1]).date()),
                "pred_date_min": str(pd.Timestamp(pred_dates[0]).date()),
                "pred_date_max": str(pd.Timestamp(pred_dates[-1]).date()),
                "n_train": int(np.isin(stamps, train_dates).sum()),
                "n_pred": int(np.isin(stamps, pred_dates).sum()),
            }
        )
    return folds


def window_matrix(batch: ModelTensors) -> np.ndarray:
    """Flattened 10-day t0_core window plus the shut-in and partial masks. Shape (N, 100)."""
    flags = batch.context_flags
    packed = np.concatenate([batch.sequence_vectors, flags], axis=-1)
    return packed.reshape(len(batch), -1)


def training_target(y_oil, wells, mode: str, means: Optional[dict]) -> np.ndarray:
    oil = np.asarray(y_oil, dtype=float).ravel()
    if mode == "oil":
        return oil.copy()
    if means is None:
        raise ValueError("Residual training needs per-well means from the fit rows")
    return oil - np.array([float(means[str(w)]) for w in wells], dtype=float)


def to_oil(pred, wells, mode: str, means: Optional[dict]) -> np.ndarray:
    out = np.asarray(pred, dtype=float).ravel()
    if mode == "oil":
        return out
    return out + np.array([float(means[str(w)]) for w in wells], dtype=float)


def well_means(panel: pd.DataFrame, date_max: Optional[str] = None) -> Dict[str, float]:
    """Mean Train oil by well, matching the T1 definition. Optional date cap keeps folds causal."""
    train = panel.loc[panel["split"].astype(str) == "train"].copy()
    train["DATEPRD"] = pd.to_datetime(train["DATEPRD"])
    if date_max is not None:
        train = train.loc[train["DATEPRD"] <= pd.Timestamp(date_max)]
    means = train.groupby("WELL_BORE_CODE")["BORE_OIL_VOL"].mean().astype(float)
    return {str(k): float(v) for k, v in means.items()}


def _fresh_net(name: str, batch: ModelTensors):
    side = batch.side
    seq = batch.seq_len
    features = int(batch.sequence_vectors.shape[-1])
    if name == "cnn":
        return CNN2DNet(CNNConfig(side=side)), "images", False
    if name == "cnn2d_lstm":
        return CNN2DLSTMNet(CNN2DLSTMConfig(side=side, seq_len=seq)), "sequences", True
    if name == "bilstm":
        return BiLSTMNet(BiLSTMConfig(n_features=features + 2, seq_len=seq)), "vectors_plus_flags", False
    if name == "mlp_matched_to_cnn":
        key = ("mlp", features, side)
        width = _WIDTHS.get(key)
        if width is None:
            _, info = matched_mlp(features, side)
            width = int(info["hidden"])
            _WIDTHS[key] = width
        return VectorMLP(features, width), "tabular", False
    if name == "unilstm_matched_to_cnn2d_lstm":
        key = ("uni", features + 2, seq, side)
        width = _WIDTHS.get(key)
        if width is None:
            _, info = matched_unilstm(features + 2, seq, side)
            width = int(info["hidden"])
            _WIDTHS[key] = width
        return UniLSTM(features + 2, width, seq), "vectors_plus_flags", False
    raise KeyError(name)


def _pack(batch: ModelTensors, kind: str, uses_flag: bool):
    x, _ = _xy(batch, kind)
    flags = batch.context_flags if uses_flag else None
    return x, flags


def run_protocol(
    name: str,
    fit_batch: ModelTensors,
    fit_y: np.ndarray,
    eval_batch: ModelTensors,
    config: dict,
    seed: int,
    audit_batch: Optional[ModelTensors] = None,
    audit_y: Optional[np.ndarray] = None,
    extra_batches: Optional[Sequence[ModelTensors]] = None,
) -> dict:
    """Select the epoch on the last 10% of fit dates, then refit on every fit date for that many epochs."""
    fit_mask, hold_mask, split_info = chronological_masks(fit_batch.dates, float(config["holdout_fraction"]))
    kind_net = _fresh_net(name, fit_batch)
    _, kind, uses_flag = kind_net
    x, flags = _pack(fit_batch, kind, uses_flag)
    y = np.asarray(fit_y, dtype=np.float64)
    seed_everything(int(seed), deterministic=True)
    net, _, _ = _fresh_net(name, fit_batch)
    audit_x = audit_f = None
    if audit_batch is not None:
        audit_x, audit_f = _pack(audit_batch, kind, uses_flag)
    selected, info = fit_torch(
        net,
        x[fit_mask],
        y[fit_mask],
        x[hold_mask],
        y[hold_mask],
        config,
        None if flags is None else flags[fit_mask],
        None if flags is None else flags[hold_mask],
        restore_best=True,
        audit_x=audit_x,
        audit_y=None if audit_y is None else np.asarray(audit_y, dtype=np.float64),
        audit_flags=audit_f,
    )
    epochs = max(1, int(info["best_epoch"]))
    seed_everything(int(seed), deterministic=True)
    refit_net, _, _ = _fresh_net(name, fit_batch)
    refit_cfg = dict(config)
    refit_cfg["max_epochs"] = epochs
    refit_cfg["patience"] = 0
    refit_net, refit_info = fit_torch(
        refit_net,
        x,
        y,
        x[hold_mask],
        y[hold_mask],
        refit_cfg,
        flags,
        None if flags is None else flags[hold_mask],
        restore_best=False,
    )
    device = _device(config)
    eval_x, eval_flags = _pack(eval_batch, kind, uses_flag)
    pred = predict_torch(refit_net, eval_x, device, eval_flags)
    extra_predictions = []
    for batch in extra_batches or ():
        extra_x, extra_flags = _pack(batch, kind, uses_flag)
        extra_predictions.append(predict_torch(refit_net, extra_x, device, extra_flags))
    return {
        "predictions": pred,
        "extra_predictions": extra_predictions,
        "history": info["history"],
        "best_epoch": epochs,
        "selection_epochs_ran": int(info["epochs_ran"]),
        "refit_epochs_ran": int(refit_info["epochs_ran"]),
        "holdout": split_info,
        "n_params": int(info["n_params"]),
    }


def scale_arrangement(raw: np.ndarray, spec: FrozenImaging) -> np.ndarray:
    mean = dict(zip(spec.feature_columns, spec.scaler_mean))
    scale = dict(zip(spec.feature_columns, spec.scaler_scale))
    out = np.empty(np.shape(raw), dtype=float)
    for i, col in enumerate(spec.arrangement):
        denom = float(scale[col]) if float(scale[col]) != 0.0 else 1.0
        out[..., i] = (np.asarray(raw[..., i], dtype=float) - float(mean[col])) / denom
    return out


def unscale_arrangement(scaled: np.ndarray, spec: FrozenImaging) -> np.ndarray:
    mean = dict(zip(spec.feature_columns, spec.scaler_mean))
    scale = dict(zip(spec.feature_columns, spec.scaler_scale))
    raw = np.empty(np.shape(scaled), dtype=float)
    for i, col in enumerate(spec.arrangement):
        raw[..., i] = np.asarray(scaled[..., i], dtype=float) * float(scale[col]) + float(mean[col])
    return raw


def extrapolation_table(train: ModelTensors, val: ModelTensors, spec: FrozenImaging) -> pd.DataFrame:
    """Fraction of validation inputs outside the min/max of the training windows."""
    raw_tr = unscale_arrangement(train.sequence_vectors, spec)
    raw_va = unscale_arrangement(val.sequence_vectors, spec)
    lo = raw_tr.reshape(-1, raw_tr.shape[-1]).min(axis=0)
    hi = raw_tr.reshape(-1, raw_tr.shape[-1]).max(axis=0)
    columns = list(spec.arrangement)
    rows = []
    wells = np.asarray(val.wells).astype(str)
    for well in sorted(set(wells.tolist())):
        mask = wells == well
        window = raw_va[mask]
        day = window[:, -1, :]
        for label, block in (("window", window.reshape(-1, window.shape[-1])), ("prediction_day", day)):
            outside = (block < lo) | (block > hi)
            rows.append(
                {
                    "well": well,
                    "scope": label,
                    "fraction_outside": float(outside.mean()),
                    "n_values": int(outside.size),
                    **{f"outside_{col}": float(outside[:, i].mean()) for i, col in enumerate(columns)},
                }
            )
    return pd.DataFrame(rows)


def save_learning_curves(histories: Dict[str, List[dict]], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(histories)
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.3 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        hist = histories[name]
        epochs = [row["epoch"] for row in hist]
        ax.plot(epochs, [row["train_mse"] for row in hist], label="train (first 90% of fit dates)")
        ax.plot(epochs, [row["val_mse"] for row in hist], label="chronological holdout")
        if hist and "audit_mse" in hist[0]:
            ax.plot(
                epochs,
                [row.get("audit_mse", np.nan) for row in hist],
                linestyle="--",
                label="locked validation, not used for stopping",
            )
        ax.set_ylabel("MSE")
        ax.set_title(name)
        ax.legend(fontsize=7)
    axes[-1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_prediction_series(dates, wells, y, series: Dict[str, np.ndarray], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wells = np.asarray(wells).astype(str)
    dates = pd.to_datetime(np.asarray(dates))
    names = sorted(set(wells.tolist()))
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.5 * len(names)))
    if len(names) == 1:
        axes = [axes]
    for ax, well in zip(axes, names):
        mask = wells == well
        order = np.argsort(dates[mask].to_numpy())
        d = dates[mask].to_numpy()[order]
        ax.plot(d, np.asarray(y)[mask][order], color="black", linewidth=1.2, label="actual")
        for name, pred in series.items():
            ax.plot(d, np.asarray(pred)[mask][order], linewidth=0.9, label=name)
        ax.set_title(well)
        ax.set_ylabel("Sm³/day")
        ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_extrapolation_figure(table: pd.DataFrame, wape_by_well: Dict[str, float], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    day = table[table["scope"] == "prediction_day"].sort_values("well")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(day["well"], day["fraction_outside"], color="#4c78a8")
    ax.set_ylabel("Fraction of prediction-day inputs outside train min/max")
    ax.set_ylim(0, max(0.05, float(day["fraction_outside"].max()) * 1.3 + 0.01))
    for i, (well, frac) in enumerate(zip(day["well"], day["fraction_outside"])):
        if well in wape_by_well:
            ax.text(i, frac, f"WAPE {wape_by_well[well]:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
