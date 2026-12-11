"""Ablation runner stub (same seeds for every variant)."""

from __future__ import annotations

from typing import Any, Dict, List


ABLATION_MATRIX: List[Dict[str, Any]] = [
    {"name": "full_cnn_lstm", "tab2img": True, "cnn": True, "lstm": True, "lags": True, "calendar": True},
    {"name": "no_tab2img", "tab2img": False, "cnn": True, "lstm": True, "lags": True, "calendar": True},
    {"name": "lstm_only", "tab2img": False, "cnn": False, "lstm": True, "lags": True, "calendar": True},
    {"name": "cnn_only", "tab2img": True, "cnn": True, "lstm": False, "lags": True, "calendar": True},
    {"name": "no_lags", "tab2img": True, "cnn": True, "lstm": True, "lags": False, "calendar": True},
    {"name": "no_calendar", "tab2img": True, "cnn": True, "lstm": True, "lags": True, "calendar": False},
    {"name": "no_outlier_cleaning", "outlier_cleaning": False},
]


def run_ablations(base_config: Dict[str, Any]) -> None:
    raise NotImplementedError("Ablations start after CNN-LSTM baseline works")
