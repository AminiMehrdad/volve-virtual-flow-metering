from src.optimize.search_space import decode_vector, dimension, sample_config, vectorize_config
import numpy as np


SPACE = {
    "parameters": {
        "n_filters_l1": {"type": "int", "low": 8, "high": 16},
        "kernel_size": {"type": "categorical", "choices": [2, 3]},
        "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
        "seq_len": {"type": "fixed", "value": 10},
    }
}


def test_sample_and_roundtrip():
    rng = np.random.default_rng(0)
    cfg = sample_config(SPACE, rng)
    assert cfg["seq_len"] == 10
    assert cfg["kernel_size"] in (2, 3)
    vec = vectorize_config(cfg, SPACE)
    assert vec.shape[0] == dimension(SPACE)
    back = decode_vector(vec, SPACE)
    assert back["seq_len"] == 10
    assert back["kernel_size"] in (2, 3)
