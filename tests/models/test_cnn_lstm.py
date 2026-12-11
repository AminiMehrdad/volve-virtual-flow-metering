"""Shape / forward-pass tests for A1_CNN1D_LSTM_v1."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.cnn_lstm import CNNLSTMConfig, CNN1DLSTMNet, CNNLSTMRegressor


def test_forward_shape():
    cfg = CNNLSTMConfig(n_features=8, seq_len=10)
    net = CNN1DLSTMNet(cfg)
    x = torch.randn(4, 10, 8)
    y = net(x)
    assert y.shape == (4,)


def test_rejects_bad_shapes():
    net = CNN1DLSTMNet(CNNLSTMConfig(n_features=8, seq_len=10))
    with pytest.raises(ValueError):
        net(torch.randn(2, 9, 8))
    with pytest.raises(ValueError):
        net(torch.randn(2, 10, 7))


def test_architecture_dict_marks_non_tab2img():
    reg = CNNLSTMRegressor(CNNLSTMConfig())
    reg.build()
    d = reg.architecture_dict()
    assert d["architecture_name"] == "A1_CNN1D_LSTM_v1"
    assert d["tab2img_used"] is False
