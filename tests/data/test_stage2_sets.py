"""Q1 windows stay leakage-free and match the Stage 1b sample counts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.model_images import SEQ_LEN, build_tensors, fit_imaging, load_panel_for_models
from src.data.stage2_sets import prepare_evaluation, prepare_set
from src.models.stage2_nets import build_network, forward_rows


def test_q1_sets_match_stage1b_counts_and_do_not_see_the_target_day():
    panel_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "daily_with_split.csv"
    if not panel_path.exists():
        pytest.skip("processed panel not present")
    panel = load_panel_for_models()
    spec = fit_imaging(panel, "t0_core")
    train_a1 = build_tensors(panel, spec, "train")
    val_a1 = build_tensors(panel, spec, "val")
    for name in ("A0", "A2", "P"):
        train, val = prepare_set(panel, name)
        assert len(train) == len(train_a1)
        assert len(val) == len(val_a1)
        assert "year" not in train.channels
        assert "BORE_OIL_VOL" not in train.channels
        assert np.array_equal(train.dates, train_a1.dates.astype("datetime64[ns]"))
    b_train, b_val = prepare_set(panel, "B")
    evaluated = prepare_evaluation(panel, "A0")
    assert set(evaluated) == {"train", "val", "test"}
    assert len(evaluated["train"]) == len(prepare_set(panel, "A0")[0])
    assert pd.Timestamp(evaluated["train"].dates.max()) <= pd.Timestamp("2015-03-31")
    assert pd.Timestamp(evaluated["test"].dates.min()) > pd.Timestamp("2015-08-31")
    assert len(b_train) and len(b_val)
    gap = (pd.to_datetime(b_val.dates) - pd.to_datetime(b_val.window_end)).days
    assert np.all(gap == 1)
    assert "BORE_OIL_VOL" in b_train.channels
    net = build_network("cnn2d_lstm", b_train)
    pred = forward_rows(net, b_train, np.arange(2), __import__("torch").device("cpu"))
    assert pred.shape == (2,)
    assert b_train.images.shape[1] == SEQ_LEN
