"""Same-day Tab2Img CNN. Input (batch, 1, H, W). Not a geological image model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CNNConfig:
    side: int = 3
    conv_channels: tuple = (16, 32)
    dense_units: int = 64
    architecture_name: str = "A1_TAB2IMG_CNN2D_v1"


class CNN2DNet(nn.Module):
    def __init__(self, config: CNNConfig):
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
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2, config.dense_units),
            nn.ReLU(),
            nn.Linear(config.dense_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4 or x.size(1) != 1:
            raise ValueError(f"CNN expects (B,1,H,W), got {tuple(x.shape)}")
        if x.size(2) != self.config.side or x.size(3) != self.config.side:
            raise ValueError(
                f"side mismatch: got {tuple(x.shape[-2:])}, expected {self.config.side}"
            )
        return self.head(self.stem(x)).squeeze(-1)


class CNNRegressor:
    def __init__(self, config: CNNConfig):
        self.config = config
        self.net: CNN2DNet | None = None

    def build(self, image_side: int | None = None) -> CNN2DNet:
        if image_side is not None:
            self.config.side = int(image_side)
        self.net = CNN2DNet(self.config)
        return self.net

    def architecture_dict(self) -> dict:
        return {
            "architecture_name": self.config.architecture_name,
            "framework": "pytorch",
            "input_shape": ["batch", 1, self.config.side, self.config.side],
            "output_shape": ["batch"],
            "tab2img_used": True,
            "adjacency": "artificial",
            "params": {
                "side": self.config.side,
                "conv_channels": list(self.config.conv_channels),
                "dense_units": self.config.dense_units,
            },
        }
