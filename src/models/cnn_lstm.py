"""
A1_CNN1D_LSTM_v1 — reproducible Conv1D–LSTM for Task A1 tabular sequences.

This is NOT an exact reproduction of the manuscript's tab2img CNN–LSTM
(architecture underspecified; Tab2Img not used here). See docs/A1_CNN_LSTM_DESIGN.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import torch
from torch import nn


@dataclass
class CNNLSTMConfig:
    n_features: int = 8
    seq_len: int = 10
    n_filters_l1: int = 16
    n_filters_l2: int = 32
    kernel_size: int = 3
    lstm_units: int = 64
    lstm_layers: int = 1
    lstm_dropout: float = 0.0
    dense_units: int = 32
    architecture_name: str = "A1_CNN1D_LSTM_v1"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class CNN1DLSTMNet(nn.Module):
    """
    Input:  (batch, seq_len, n_features)
    Output: (batch,) oil volume predictions
    """

    def __init__(self, config: CNNLSTMConfig):
        super().__init__()
        self.config = config
        k = int(config.kernel_size)
        if k < 1:
            raise ValueError("kernel_size must be >= 1")
        pad = k // 2
        self.conv = nn.Sequential(
            nn.Conv1d(
                in_channels=config.n_features,
                out_channels=config.n_filters_l1,
                kernel_size=k,
                padding=pad,
            ),
            nn.ReLU(),
            nn.Conv1d(
                in_channels=config.n_filters_l1,
                out_channels=config.n_filters_l2,
                kernel_size=k,
                padding=pad,
            ),
            nn.ReLU(),
        )
        lstm_dropout = float(config.lstm_dropout) if config.lstm_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.n_filters_l2,
            hidden_size=config.lstm_units,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(config.lstm_units, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        if x.dim() != 3:
            raise ValueError(f"Expected (B,T,F), got shape {tuple(x.shape)}")
        if x.size(1) != self.config.seq_len:
            raise ValueError(
                f"seq_len mismatch: got {x.size(1)}, expected {self.config.seq_len}"
            )
        if x.size(2) != self.config.n_features:
            raise ValueError(
                f"n_features mismatch: got {x.size(2)}, expected {self.config.n_features}"
            )
        h = self.conv(x.transpose(1, 2))  # (B, C, T)
        h = h.transpose(1, 2)  # (B, T, C)
        out, _ = self.lstm(h)
        last = out[:, -1, :]
        y = self.head(last).squeeze(-1)
        return y


class CNNLSTMRegressor:
    """Thin wrapper keeping architecture separate from training loops."""

    def __init__(self, config: CNNLSTMConfig):
        self.config = config
        self.net: Optional[CNN1DLSTMNet] = None

    def build(self) -> CNN1DLSTMNet:
        self.net = CNN1DLSTMNet(self.config)
        return self.net

    def architecture_dict(self) -> dict:
        return {
            "architecture_name": self.config.architecture_name,
            "framework": "pytorch",
            "variant_note": (
                "Conv1D over time with feature channels, then LSTM; "
                "NOT manuscript tab2img CNN–LSTM reproduction."
            ),
            "input_shape": ["batch", self.config.seq_len, self.config.n_features],
            "output_shape": ["batch"],
            "params": self.config.to_dict(),
            "tab2img_used": False,
        }
