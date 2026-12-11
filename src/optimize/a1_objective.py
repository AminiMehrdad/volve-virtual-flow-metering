"""Validation-only objective for A1 CNN–LSTM HPO trials."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from src.train.train_a1_cnn_lstm import train_a1_cnn_lstm


def make_a1_val_objective(
    base_config: Dict[str, Any],
    *,
    trial_epochs: int,
    early_stopping_patience: int,
    device: str,
    results_dir: str,
) -> Any:
    """
    Returns callable(params) -> val_loss (minimize).
    Never scores Test. Each call writes a DEVELOPMENT run under results_dir.
    """

    def objective(params: Dict[str, Any]) -> float:
        cfg = deepcopy(base_config)
        cfg["run_status"] = "DEVELOPMENT"
        cfg["epochs"] = int(trial_epochs)
        cfg["early_stopping_patience"] = int(early_stopping_patience)
        cfg["device"] = device
        cfg["results_dir"] = results_dir
        # Map searched keys
        for k, v in params.items():
            if k == "sequence_length":
                cfg["seq_len"] = int(v)
            else:
                cfg[k] = v
        # Unique run id via seed+params hash handled inside train via config_hash
        cfg.pop("run_id", None)
        out = train_a1_cnn_lstm(cfg)
        meta = out["run_meta"]
        # Prefer best_val_loss from smoke summary
        best = out["smoke_summary"].get("best_val_loss")
        if best is None:
            best = meta.get("validation_metrics_smoke_only", {}).get("MSE")
        return float(best)

    return objective
