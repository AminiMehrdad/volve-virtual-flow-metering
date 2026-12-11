"""Train-only image builder: formulas, causality, shapes, no test in the fit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.model_images import (
    ARM_FEATURES,
    DELTA_NAMES,
    DROP_GAP,
    ENGINEERED,
    PRIMARY_ARM,
    build_tensors,
    expected_side,
    fit_imaging,
    iter_sample_decisions,
    materialize_features,
)
from src.features.physical_a1 import A1_BASE_SENSORS  # noqa: F401
from src.models.suite import architecture_catalog, build_cnn, build_cnn2d_lstm, build_bilstm
from src.models.linear_xgb import LinearXGBConfig, LinearXGBoostLinear


def _panel(n_per_well: int = 12) -> pd.DataFrame:
    rows = []
    for well, oil, whp0 in (("W1", 100.0, 10.0), ("W2", 40.0, 5.0)):
        for i in range(n_per_well):
            split = "train" if i < 8 else ("val" if i < 10 else "test")
            rows.append(
                {
                    "DATEPRD": pd.Timestamp("2014-01-01") + pd.Timedelta(days=i),
                    "WELL_BORE_CODE": well,
                    "split": split,
                    "is_operating": True,
                    "ON_STREAM_HRS": 24.0,
                    "AVG_DOWNHOLE_PRESSURE": 200.0 + i,
                    "AVG_DOWNHOLE_TEMPERATURE": 100.0,
                    "AVG_DP_TUBING": 50.0,
                    "AVG_CHOKE_SIZE_P": 50.0,
                    "AVG_WHP_P": whp0 + i,
                    "AVG_WHT_P": 40.0,
                    "DP_CHOKE_SIZE": 16.0,
                    "BORE_OIL_VOL": oil + i,
                }
            )
    return pd.DataFrame(rows)


def test_locked_feature_counts_and_sides():
    assert ARM_FEATURES["t0_core"] == list(A1_BASE_SENSORS)
    assert len(ARM_FEATURES["t0_eng"]) == 16
    assert len(ARM_FEATURES["t2_core"]) == 14
    assert len(ARM_FEATURES["t2_eng"]) == 22
    assert expected_side("t0_core") == 3
    assert expected_side("t0_eng") == 4
    assert expected_side("t2_core") == 4
    assert expected_side("t2_eng") == 5
    banned = ("year", "month", "day", "BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL")
    for cols in ARM_FEATURES.values():
        for name in cols:
            assert name not in banned
            assert not name.startswith("well_")


def test_engineered_formulas_and_causal_deltas():
    df = _panel(4)
    df.loc[df.index[0], "AVG_WHP_P"] = np.nan
    medians = {c: 0.0 for c in A1_BASE_SENSORS}
    medians["AVG_WHP_P"] = 7.0
    featured = materialize_features(df, "t2_eng", medians)
    w1 = featured[featured.WELL_BORE_CODE == "W1"].sort_values("DATEPRD")
    assert w1["d_AVG_WHP_P"].iloc[0] == 0.0
    assert w1["choke_opening_frac"].iloc[1] == pytest.approx(0.5)
    assert w1["hours_frac"].iloc[1] == pytest.approx(1.0)
    assert w1["orifice_proxy"].iloc[1] == pytest.approx(0.5 * 4.0)
    assert w1["whp_over_choke"].iloc[1] == pytest.approx(w1["AVG_WHP_P"].iloc[1] / 51.0)
    assert w1["P_recon_error"].iloc[1] == pytest.approx(
        w1["AVG_DOWNHOLE_PRESSURE"].iloc[1] - (w1["AVG_WHP_P"].iloc[1] + 50.0)
    )
    # Leading NaN uses the train median, not the next observed value.
    assert w1["AVG_WHP_P"].iloc[0] == pytest.approx(7.0)
    assert set(ENGINEERED).issubset(featured.columns)
    assert set(DELTA_NAMES).issubset(featured.columns)


def test_scaler_and_layout_ignore_test_rows():
    df = _panel()
    spec = fit_imaging(df, "t0_core")
    mutated = df.copy()
    mutated.loc[mutated.split == "test", "AVG_WHP_P"] = 10_000.0
    mutated.loc[mutated.split == "test", "BORE_OIL_VOL"] = -999.0
    other = fit_imaging(mutated, "t0_core")
    assert spec.scaler_mean == pytest.approx(other.scaler_mean)
    assert spec.arrangement == other.arrangement
    assert spec.side == 3
    assert spec.well_train_mean_oil["W1"] == pytest.approx(df[(df.WELL_BORE_CODE == "W1") & (df.split == "train")].BORE_OIL_VOL.mean())


def test_windows_stay_inside_one_well_and_split():
    df = _panel(12)
    spec = fit_imaging(df, "t0_eng")
    train = build_tensors(df, spec, "train")
    val = build_tensors(df, spec, "val")
    assert train.cnn_images.shape[1:] == (1, 4, 4)
    assert train.sequence_images.shape[1:] == (10, 1, 4, 4)
    assert train.sequence_vectors.shape[1:] == (10, 16)
    assert train.tabular.shape[1] == 16
    assert len(train) == 0
    assert len(val) == 2
    # 8 train days, L=10 -> no train window. Use a longer train to check non-empty.
    long = _panel(20)
    long.loc[long.index, "split"] = "train"
    long.loc[long.groupby("WELL_BORE_CODE").tail(2).index, "split"] = "val"
    spec_long = fit_imaging(long, "t2_core")
    built = build_tensors(long, spec_long, "train")
    assert len(built) > 0
    assert built.sequence_images.shape[-2:] == (4, 4)
    # 14 features padded to 16 pixels.
    assert np.all(built.cnn_images[:, 0].reshape(len(built), -1)[:, 14:] == 0.0)


def test_residual_undefined_for_unseen_well():
    df = _panel()
    spec = fit_imaging(df, "t0_core")
    extra = df[df.WELL_BORE_CODE == "W1"].copy()
    extra["WELL_BORE_CODE"] = "NEW"
    extra["split"] = "val"
    # Give NEW a train-length history so a window exists, but no train oil mean.
    extra_train = extra.copy()
    extra_train["split"] = "val"
    panel = pd.concat([df, extra_train], ignore_index=True)
    with pytest.raises(KeyError):
        build_tensors(panel, spec, "val", target_mode="residual")


def test_models_forward_on_built_images():
    df = _panel(16)
    df["split"] = "train"
    spec = fit_imaging(df, "t0_core")
    batch = build_tensors(df, spec, "train")
    assert len(batch) > 0
    cnn = build_cnn(spec).net
    seq = build_cnn2d_lstm(spec).net
    bi = build_bilstm(spec).net
    flags = torch.tensor(batch.context_flags[:4], dtype=torch.float32)
    vectors = torch.tensor(batch.sequence_vectors[:4], dtype=torch.float32)
    y_cnn = cnn(torch.tensor(batch.cnn_images[:4], dtype=torch.float32))
    y_seq = seq(torch.tensor(batch.sequence_images[:4], dtype=torch.float32), flags)
    y_bi = bi(torch.cat([vectors, flags], dim=-1))
    assert tuple(y_cnn.shape) == (4,)
    assert tuple(y_seq.shape) == (4,)
    assert tuple(y_bi.shape) == (4,)
    catalog = architecture_catalog(spec)
    assert catalog["models"]["cnn"]["tab2img_used"] is True
    assert catalog["models"]["bilstm"]["tab2img_used"] is False
    assert catalog["models"]["linear_xgb"]["uses_test_for_fit"] is False


def test_linear_stack_uses_expanding_date_folds():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8))
    y = x[:, 0] * 2 + rng.normal(scale=0.1, size=40)
    dates = pd.date_range("2014-01-01", periods=30, freq="D")
    model = LinearXGBoostLinear(LinearXGBConfig(n_estimators=8, n_folds=3, max_depth=2))
    model.fit(x[:30], y[:30], dates=dates)
    pred = model.predict(x[30:])
    assert pred.shape == (10,)
    assert np.isfinite(pred).all()
    assert model.architecture_dict()["random_kfold"] is False
    bounds = model.fold_boundaries
    assert len(bounds) == 3
    for b in bounds:
        assert b.pred_date_min > b.train_date_max
    assert bounds[0].train_date_max < bounds[-1].pred_date_max


def test_real_panel_layouts_if_present():
    path = ROOT / "data" / "processed" / "daily_with_split.csv"
    if not path.exists():
        pytest.skip("processed panel not present")
    from src.data.model_images import load_panel_for_models

    panel = load_panel_for_models()
    spec = fit_imaging(panel, "t0_eng")
    assert spec.side == 4
    assert len(spec.arrangement) == 16
    train = build_tensors(panel, spec, "train")
    val = build_tensors(panel, spec, "val")
    assert len(train) > 0 and len(val) > 0
    assert pd.Timestamp(train.dates.max()) <= pd.Timestamp("2015-03-31")
    assert pd.Timestamp(val.dates.min()) > pd.Timestamp("2015-03-31")
    assert pd.Timestamp(val.dates.max()) <= pd.Timestamp("2015-08-31")


def _gap_panel() -> pd.DataFrame:
    dates = list(pd.date_range("2014-01-01", periods=2, freq="D")) + [pd.Timestamp("2014-01-22")]
    rows = []
    for i, date in enumerate(dates):
        rows.append(
            {
                "DATEPRD": date,
                "WELL_BORE_CODE": "W1",
                "split": "train",
                "is_operating": True,
                "is_shutin": False,
                "is_partial": False,
                "ON_STREAM_HRS": 24.0,
                "AVG_DOWNHOLE_PRESSURE": 200.0 + 10 * i,
                "AVG_DOWNHOLE_TEMPERATURE": 100.0,
                "AVG_DP_TUBING": 50.0,
                "AVG_CHOKE_SIZE_P": 40.0 + i,
                "AVG_WHP_P": 10.0 + i,
                "AVG_WHT_P": 40.0,
                "DP_CHOKE_SIZE": 16.0 + i,
                "BORE_OIL_VOL": 100.0 + i,
            }
        )
    return pd.DataFrame(rows)


def test_deltas_across_one_day_and_twenty_day_gaps():
    featured = materialize_features(_gap_panel(), "t2_core", {c: 0.0 for c in A1_BASE_SENSORS})
    g = featured.sort_values("DATEPRD")
    assert g["days_since_prev_row"].tolist() == pytest.approx([0.0, 1.0, 20.0])
    assert g["d_AVG_WHP_P"].iloc[0] == 0.0
    assert g["d_AVG_WHP_P"].iloc[1] == pytest.approx(1.0)
    assert g["d_AVG_WHP_P"].iloc[2] == pytest.approx(1.0)
    decisions = iter_sample_decisions(g, seq_len=10)
    restart = [d for d in decisions if pd.Timestamp(d["date"]) == pd.Timestamp("2014-01-22")]
    assert restart[0]["reason"] == DROP_GAP
    assert all(d["reason"] != None or d["window"]["DATEPRD"].max() <= d["date"] for d in decisions)


def test_future_perturbation_does_not_change_day_t():
    df = _panel(16)
    df["split"] = "train"
    df["is_shutin"] = False
    df["is_partial"] = False
    spec = fit_imaging(df, "t0_core")
    before = build_tensors(df, spec, "train")
    target = pd.Timestamp(before.dates[3])
    well = before.wells[3]
    mutated = df.copy()
    same = (mutated.WELL_BORE_CODE == well) & (pd.to_datetime(mutated.DATEPRD) > target)
    for col in A1_BASE_SENSORS:
        mutated.loc[same, col] = mutated.loc[same, col].astype(float) + 1000.0
    after = build_tensors(mutated, spec, "train")
    idx_b = int(np.where(before.dates == np.datetime64(target))[0][0])
    idx_a = int(np.where(after.dates == np.datetime64(target))[0][0])
    assert np.array_equal(before.sequence_images[idx_b], after.sequence_images[idx_a])
    assert np.array_equal(before.sequence_vectors[idx_b], after.sequence_vectors[idx_a])
    assert before.y[idx_b] == after.y[idx_a]


def test_every_window_is_one_well_and_not_future():
    df = _panel(16)
    df["split"] = "train"
    spec = fit_imaging(df, PRIMARY_ARM)
    batch = build_tensors(df, spec, "train")
    assert len(batch) > 0
    for i in range(len(batch)):
        assert batch.wells[i] in {"W1", "W2"}
        # 10 calendar days ending on the prediction date: the image tensor itself has no dates,
        # so re-read the decision for that date.
    decisions = [d for d in iter_sample_decisions(df, 10) if d["reason"] is None]
    for d in decisions:
        window = d["window"]
        assert window["WELL_BORE_CODE"].nunique() == 1
        assert (pd.to_datetime(window["DATEPRD"]) <= pd.Timestamp(d["date"])).all()
        delta = pd.to_datetime(window["DATEPRD"]).diff().dt.days.iloc[1:]
        assert (delta == 1).all()


def test_rebuild_is_deterministic():
    df = _panel(16)
    df["split"] = "train"
    a = build_tensors(df, fit_imaging(df, "t0_core"), "train")
    b = build_tensors(df, fit_imaging(df, "t0_core"), "train")
    assert a.content_hash() == b.content_hash()


def test_hours_above_24_5_dropped_after_scaling():
    df = _panel(16)
    df["split"] = "train"
    df.loc[df.index[12], "ON_STREAM_HRS"] = 25.0
    spec = fit_imaging(df, "t0_core")
    batch = build_tensors(df, spec, "train")
    banned_date = pd.Timestamp(df.loc[df.index[12], "DATEPRD"])
    banned_well = df.loc[df.index[12], "WELL_BORE_CODE"]
    pairs = {(w, pd.Timestamp(d)) for w, d in zip(batch.wells.tolist(), batch.dates.tolist())}
    assert (banned_well, banned_date) not in pairs
    # The other well shares the calendar date and must still be a sample.
    other = "W2" if banned_well == "W1" else "W1"
    assert (other, banned_date) in pairs


def test_primary_arm_is_predeclared():
    from src.utils.io import load_yaml

    cfg = load_yaml("configs/model_inputs.yaml")
    assert cfg["primary_arm"] == "t0_core"
    assert "t0_eng" in cfg["ablation_arms"]
    assert cfg["selection_rule"].startswith("primary_arm_predeclared")
