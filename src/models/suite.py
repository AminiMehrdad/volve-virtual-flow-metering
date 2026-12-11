"""Build every paper-family network from a frozen imaging spec."""

from __future__ import annotations

from src.data.model_images import FrozenImaging
from src.models.bilstm import BiLSTMConfig, BiLSTMRegressor
from src.models.cnn import CNNConfig, CNNRegressor
from src.models.cnn2d_lstm import CNN2DLSTMConfig, CNN2DLSTMRegressor
from src.models.linear_xgb import LinearXGBConfig, LinearXGBoostLinear


def build_cnn(spec: FrozenImaging) -> CNNRegressor:
    model = CNNRegressor(CNNConfig(side=spec.side))
    model.build()
    return model


def build_cnn2d_lstm(spec: FrozenImaging) -> CNN2DLSTMRegressor:
    model = CNN2DLSTMRegressor(CNN2DLSTMConfig(side=spec.side, seq_len=spec.seq_len))
    model.build()
    return model


def build_bilstm(spec: FrozenImaging) -> BiLSTMRegressor:
    # Arrangement features plus the two context flags at each step.
    model = BiLSTMRegressor(
        BiLSTMConfig(n_features=len(spec.arrangement) + 2, seq_len=spec.seq_len)
    )
    model.build()
    return model


def build_linear_xgb(config: LinearXGBConfig | None = None) -> LinearXGBoostLinear:
    return LinearXGBoostLinear(config or LinearXGBConfig())


def architecture_catalog(spec: FrozenImaging) -> dict:
    return {
        "arm": spec.arm,
        "side": spec.side,
        "n_features": len(spec.arrangement),
        "models": {
            "cnn": build_cnn(spec).architecture_dict(),
            "cnn2d_lstm": build_cnn2d_lstm(spec).architecture_dict(),
            "bilstm": build_bilstm(spec).architecture_dict(),
            "linear_xgb": build_linear_xgb().architecture_dict(),
        },
    }
