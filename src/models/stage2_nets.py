"""Stage 2 networks. Oil lags enter at the head, not as pixels. Dropout 0 matches Stage 1b."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import nn

from src.data.stage2_sets import SetBatch, design_matrix


def _stem(side: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
    )


class CNNHead(nn.Module):
    def __init__(self, side: int, n_lags: int, dense: int = 64):
        super().__init__()
        self.side = side
        self.n_lags = n_lags
        self.stem = _stem(side)
        self.head = nn.Sequential(nn.Linear(32 + n_lags, dense), nn.ReLU(), nn.Linear(dense, 1))

    def forward(self, image: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        if image.dim() == 3:
            image = image.unsqueeze(1)
        emb = self.stem(image).flatten(1)
        if self.n_lags:
            emb = torch.cat([emb, lags], dim=-1)
        return self.head(emb).squeeze(-1)


class CNN2DHead(nn.Module):
    def __init__(self, side: int, seq_len: int, n_lags: int, lstm_units: int = 64, dense: int = 64, dropout: float = 0.0):
        super().__init__()
        self.side = side
        self.seq_len = seq_len
        self.n_lags = n_lags
        self.stem = _stem(side)
        self.lstm = nn.LSTM(32 + 2, lstm_units, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(float(dropout))
        self.head = nn.Sequential(nn.Linear(lstm_units + n_lags, dense), nn.ReLU(), nn.Linear(dense, 1))

    def forward(self, images: torch.Tensor, flags: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = images.shape
        emb = self.stem(images.reshape(b * t, c, h, w)).flatten(1).view(b, t, -1)
        out, _ = self.lstm(torch.cat([emb, flags], dim=-1))
        hidden = self.drop(out[:, -1, :])
        if self.n_lags:
            hidden = torch.cat([hidden, lags], dim=-1)
        return self.head(hidden).squeeze(-1)


class SequenceHead(nn.Module):
    def __init__(self, n_features: int, seq_len: int, n_lags: int, hidden: int, bidirectional: bool):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.n_lags = n_lags
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True, bidirectional=bidirectional)
        width = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Linear(width + n_lags, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)
        hidden = out[:, -1, :]
        if self.n_lags:
            hidden = torch.cat([hidden, lags], dim=-1)
        return self.head(hidden).squeeze(-1)


class FlatMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, mid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, mid),
            nn.ReLU(),
            nn.Linear(mid, 1),
        )

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        return self.net(flat).squeeze(-1)


def _n_params(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def _closest(target: int, build, lo: int = 8, hi: int = 256) -> Tuple[nn.Module, int]:
    best, gap, width = None, None, lo
    for candidate in range(lo, hi + 1):
        net = build(candidate)
        delta = abs(_n_params(net) - target)
        if gap is None or delta < gap:
            best, gap, width = net, delta, candidate
    return best, width


def build_network(name: str, batch: SetBatch, **hp) -> nn.Module:
    n_lags = int(batch.lags.shape[1])
    seq = int(batch.daily.shape[1])
    daily_f = int(batch.daily.shape[-1])
    side = int(batch.side)
    if name == "cnn":
        return CNNHead(side, n_lags)
    if name == "cnn2d_lstm":
        return CNN2DHead(
            side,
            seq,
            n_lags,
            lstm_units=int(hp.get("lstm_units", 64)),
            dense=int(hp.get("dense_units", 64)),
            dropout=float(hp.get("dropout", 0.0)),
        )
    if name == "bilstm":
        return SequenceHead(daily_f + 2, seq, n_lags, hidden=64, bidirectional=True)
    if name == "mlp_matched_to_cnn":
        target = _n_params(CNNHead(side, n_lags))
        flat = seq * (daily_f + 2) + n_lags
        net, _ = _closest(target, lambda width: FlatMLP(flat, width))
        return net
    if name == "unilstm_matched_to_cnn2d_lstm":
        target = _n_params(CNN2DHead(side, seq, n_lags))
        net, _ = _closest(target, lambda width: SequenceHead(daily_f + 2, seq, n_lags, width, False))
        return net
    raise KeyError(name)


def _cached(batch: SetBatch):
    seq = getattr(batch, "_seq", None)
    if seq is None:
        seq = np.concatenate([batch.daily, batch.flags], axis=-1).astype(np.float32)
        batch._seq = seq
        batch._flat = design_matrix(batch).astype(np.float32)
        batch._last = np.asarray(batch.images[:, -1], dtype=np.float32)
        batch._images = np.asarray(batch.images, dtype=np.float32)
        batch._flags = np.asarray(batch.flags, dtype=np.float32)
        batch._lags = np.asarray(batch.lags, dtype=np.float32)
    return batch


def forward_rows(net: nn.Module, batch: SetBatch, index, device: torch.device) -> torch.Tensor:
    ready = _cached(batch)
    ix = np.asarray(index)
    lags = torch.as_tensor(ready._lags[ix], device=device)
    if isinstance(net, CNNHead):
        return net(torch.as_tensor(ready._last[ix], device=device), lags)
    if isinstance(net, CNN2DHead):
        return net(
            torch.as_tensor(ready._images[ix], device=device),
            torch.as_tensor(ready._flags[ix], device=device),
            lags,
        )
    if isinstance(net, SequenceHead):
        return net(torch.as_tensor(ready._seq[ix], device=device), lags)
    if isinstance(net, FlatMLP):
        return net(torch.as_tensor(ready._flat[ix], device=device))
    raise TypeError(type(net))
