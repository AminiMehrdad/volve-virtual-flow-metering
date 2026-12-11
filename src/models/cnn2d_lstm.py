"""
Tab2Img Conv2D stem + LSTM.

Input (batch, seq_len, 1, H, W). The stem is shared across time.
This is the primary image sequence model. It is not the manuscript's
unspecified 37-feature network.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CNN2DLSTMConfig:
    side: int = 3
    seq_len: int = 10
    conv_channels: tuple = (16, 32)
    lstm_units: int = 64
    dense_units: int = 64
    architecture_name: str = "A1_TAB2IMG_CNN2D_LSTM_v1"


class CNN2DLSTMNet(nn.Module):
    def __init__(self, config: CNN2DLSTMConfig):
        super().__init__()
        self.config = config
        c1, c2 = config.conv_channels
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.lstm = nn.LSTM(input_size=c2 + 2, hidden_size=config.lstm_units, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(config.lstm_units, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor, flags: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"CNN2D-LSTM expects (B,T,1,H,W), got {tuple(x.shape)}")
        b, t, c, h, w = x.shape
        if t != self.config.seq_len or c != 1 or h != self.config.side or w != self.config.side:
            raise ValueError(
                f"shape {tuple(x.shape)} != (B,{self.config.seq_len},1,{self.config.side},{self.config.side})"
            )
        emb = self.stem(x.reshape(b * t, c, h, w)).flatten(1).view(b, t, -1)
        if flags is None:
            flags = torch.zeros(b, t, 2, device=x.device, dtype=emb.dtype)
        if flags.shape != (b, t, 2):
            raise ValueError(f"flags shape {tuple(flags.shape)} != {(b, t, 2)}")
        out, _ = self.lstm(torch.cat([emb, flags.to(dtype=emb.dtype)], dim=-1))
        return self.head(out[:, -1, :]).squeeze(-1)


class CNN2DLSTMRegressor:
    def __init__(self, config: CNN2DLSTMConfig):
        self.config = config
        self.net: CNN2DLSTMNet | None = None

    def build(self) -> CNN2DLSTMNet:
        self.net = CNN2DLSTMNet(self.config)
        return self.net

    def architecture_dict(self) -> dict:
        return {
            "architecture_name": self.config.architecture_name,
            "framework": "pytorch",
            "input_shape": ["batch", self.config.seq_len, 1, self.config.side, self.config.side],
            "output_shape": ["batch"],
            "tab2img_used": True,
            "adjacency": "artificial",
            "params": {
                "side": self.config.side,
                "seq_len": self.config.seq_len,
                "conv_channels": list(self.config.conv_channels),
                "lstm_units": self.config.lstm_units,
                "dense_units": self.config.dense_units,
            },
        }
