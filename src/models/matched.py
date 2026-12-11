"""Architecture ablations with parameter counts matched to the image models."""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from src.models.cnn import CNN2DNet, CNNConfig
from src.models.cnn2d_lstm import CNN2DLSTMConfig, CNN2DLSTMNet


def n_params(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


class VectorMLP(nn.Module):
    """Same-day vector MLP. Width is chosen to match the CNN parameter count."""

    def __init__(self, n_features: int, hidden: int, mid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, mid),
            nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"MLP expects (B,F), got {tuple(x.shape)}")
        return self.net(x).squeeze(-1)


class UniLSTM(nn.Module):
    """Unidirectional LSTM on the vector sequence. Hidden size matches CNN2D-LSTM."""

    def __init__(self, n_features: int, hidden: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.size(1) != self.seq_len or x.size(2) != self.n_features:
            raise ValueError(
                f"UniLSTM expects (B,{self.seq_len},{self.n_features}), got {tuple(x.shape)}"
            )
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _closest(target: int, build: Callable[[int], nn.Module], lo: int, hi: int) -> tuple[nn.Module, int]:
    best_net = None
    best_gap = None
    best_width = lo
    for width in range(lo, hi + 1):
        net = build(width)
        gap = abs(n_params(net) - target)
        if best_gap is None or gap < best_gap:
            best_net = net
            best_gap = gap
            best_width = width
    assert best_net is not None
    return best_net, best_width


def matched_mlp(n_features: int, side: int) -> tuple[VectorMLP, dict]:
    target = n_params(CNN2DNet(CNNConfig(side=side)))
    net, width = _closest(
        target,
        lambda w: VectorMLP(n_features, w),
        lo=8,
        hi=256,
    )
    return net, {"target_params": target, "matched_params": n_params(net), "hidden": width}


def matched_unilstm(n_features: int, seq_len: int, side: int) -> tuple[UniLSTM, dict]:
    target = n_params(CNN2DLSTMNet(CNN2DLSTMConfig(side=side, seq_len=seq_len)))
    net, width = _closest(
        target,
        lambda w: UniLSTM(n_features, w, seq_len),
        lo=8,
        hi=256,
    )
    return net, {"target_params": target, "matched_params": n_params(net), "hidden": width}
