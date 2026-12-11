"""A1 ablation networks: CNN-only and LSTM-only (tabular sequences)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

import torch
from torch import nn

from src.models.cnn_lstm import CNNLSTMConfig, CNN1DLSTMNet


@dataclass
class AblationNetConfig:
    n_features: int = 8
    seq_len: int = 10
    n_filters_l1: int = 16
    n_filters_l2: int = 32
    kernel_size: int = 3
    lstm_units: int = 64
    lstm_layers: int = 1
    lstm_dropout: float = 0.0
    dense_units: int = 32
    architecture_name: str = "A1_ablation"


class CNN1DOnlyNet(nn.Module):
    """Conv1D over time → global average pool → MLP."""

    def __init__(self, config: AblationNetConfig):
        super().__init__()
        self.config = config
        k = int(config.kernel_size)
        pad = k // 2
        self.conv = nn.Sequential(
            nn.Conv1d(config.n_features, config.n_filters_l1, k, padding=pad),
            nn.ReLU(),
            nn.Conv1d(config.n_filters_l1, config.n_filters_l2, k, padding=pad),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(config.n_filters_l2, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # B,C,T
        h = h.mean(dim=-1)
        return self.head(h).squeeze(-1)


class LSTMOnlyNet(nn.Module):
    """LSTM on raw features → last hidden → MLP."""

    def __init__(self, config: AblationNetConfig):
        super().__init__()
        self.config = config
        drop = float(config.lstm_dropout) if config.lstm_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.lstm_units,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=drop,
        )
        self.head = nn.Sequential(
            nn.Linear(config.lstm_units, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def build_a1_net(architecture: str, cfg: Dict[str, Any]) -> nn.Module:
    arch = str(architecture)
    common = AblationNetConfig(
        n_features=int(cfg["n_features"]),
        seq_len=int(cfg["seq_len"]),
        n_filters_l1=int(cfg.get("n_filters_l1", 16)),
        n_filters_l2=int(cfg.get("n_filters_l2", 32)),
        kernel_size=int(cfg.get("kernel_size", 3)),
        lstm_units=int(cfg.get("lstm_units", 64)),
        lstm_layers=int(cfg.get("lstm_layers", 1)),
        lstm_dropout=float(cfg.get("lstm_dropout", 0.0)),
        dense_units=int(cfg.get("dense_units", 32)),
        architecture_name=arch,
    )
    if arch in {"A1_CNN1D_LSTM_v1", "cnn_lstm"}:
        return CNN1DLSTMNet(
            CNNLSTMConfig(
                n_features=common.n_features,
                seq_len=common.seq_len,
                n_filters_l1=common.n_filters_l1,
                n_filters_l2=common.n_filters_l2,
                kernel_size=common.kernel_size,
                lstm_units=common.lstm_units,
                lstm_layers=common.lstm_layers,
                lstm_dropout=common.lstm_dropout,
                dense_units=common.dense_units,
                architecture_name="A1_CNN1D_LSTM_v1",
            )
        )
    if arch in {"A1_CNN1D_only", "cnn_only"}:
        return CNN1DOnlyNet(common)
    if arch in {"A1_LSTM_only", "lstm_only"}:
        return LSTMOnlyNet(common)
    raise ValueError(f"Unknown architecture {arch}")
