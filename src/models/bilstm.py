"""Bidirectional LSTM on tabular sensor sequences. Input (batch, seq_len, n_features)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class BiLSTMConfig:
    n_features: int = 8
    seq_len: int = 10
    hidden: int = 64
    dense_units: int = 64
    architecture_name: str = "A1_BILSTM_v1"


class BiLSTMNet(nn.Module):
    def __init__(self, config: BiLSTMConfig):
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(config.hidden * 2, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"BiLSTM expects (B,T,F), got {tuple(x.shape)}")
        if x.size(1) != self.config.seq_len or x.size(2) != self.config.n_features:
            raise ValueError(
                f"shape {tuple(x.shape)} != (B,{self.config.seq_len},{self.config.n_features})"
            )
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class BiLSTMRegressor:
    def __init__(self, config: BiLSTMConfig):
        self.config = config
        self.net: BiLSTMNet | None = None

    def build(self, n_features: int | None = None, seq_len: int | None = None) -> BiLSTMNet:
        if n_features is not None:
            self.config.n_features = int(n_features)
        if seq_len is not None:
            self.config.seq_len = int(seq_len)
        self.net = BiLSTMNet(self.config)
        return self.net

    def architecture_dict(self) -> dict:
        return {
            "architecture_name": self.config.architecture_name,
            "framework": "pytorch",
            "input_shape": ["batch", self.config.seq_len, self.config.n_features],
            "output_shape": ["batch"],
            "tab2img_used": False,
            "params": {
                "n_features": self.config.n_features,
                "seq_len": self.config.seq_len,
                "hidden": self.config.hidden,
                "bidirectional": True,
            },
        }
