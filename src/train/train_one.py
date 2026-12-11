"""Train a single configured experiment."""

from __future__ import annotations

from typing import Any, Dict


def train_one(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dispatch by task/model.

    Supported now:
      - task A1 + model cnn_lstm / A1_CNN1D_LSTM_v1  (train/val only; no test)
    """
    task = str(config.get("task", "")).upper()
    model = str(config.get("model", "")).lower()

    if task in {"A1", "A1_VFM", "A_VFM"} and model in {
        "cnn_lstm",
        "a1_cnn1d_lstm_v1",
        "cnn1d_lstm",
    }:
        from src.train.train_a1_cnn_lstm import train_a1_cnn_lstm

        return train_a1_cnn_lstm(config)

    raise NotImplementedError(
        f"train_one does not yet support task={task!r} model={model!r}. "
        "Implemented: Task A1 + cnn_lstm (NON_PRODUCTION_SMOKE path)."
    )
