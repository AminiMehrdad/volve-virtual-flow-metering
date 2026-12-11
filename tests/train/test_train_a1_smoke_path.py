"""Training-path unit tests (no production runs; may use tiny synthetic data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.a1_sequences import A1SequenceSpec, build_a1_sequence_batch, fit_preprocessor_on_train
from src.features.physical_a1 import A1_BASE_SENSORS
from src.train.train_a1_cnn_lstm import train_a1_cnn_lstm


def _mini_panel(tmp_path: Path) -> Path:
    """Create a tiny locked-split-like panel for path tests."""
    rows = []
    # enough train + val days for seq_len=5
    train_dates = pd.date_range("2015-01-01", periods=20, freq="D")
    val_dates = pd.date_range("2015-04-01", periods=12, freq="D")
    for well in ["NO 15/9-F-14 H", "NO 15/9-F-12 H"]:
        for i, d in enumerate(list(train_dates) + list(val_dates)):
            split = "train" if d <= pd.Timestamp("2015-03-31") else (
                "val" if d <= pd.Timestamp("2015-08-31") else "test"
            )
            rec = {
                "WELL_BORE_CODE": well,
                "DATEPRD": d,
                "split": split,
                "is_operating": True,
                "BORE_OIL_VOL": float(200 + i),
                "BORE_GAS_VOL": 1.0,
                "BORE_WAT_VOL": 1.0,
            }
            for j, c in enumerate(A1_BASE_SENSORS):
                rec[c] = float(1 + j + 0.01 * i)
            rows.append(rec)
    # add a few test rows that must never be scored
    for i, d in enumerate(pd.date_range("2015-09-01", periods=5, freq="D")):
        rec = {
            "WELL_BORE_CODE": "NO 15/9-F-14 H",
            "DATEPRD": d,
            "split": "test",
            "is_operating": True,
            "BORE_OIL_VOL": 9999.0,
            "BORE_GAS_VOL": 1.0,
            "BORE_WAT_VOL": 1.0,
        }
        for j, c in enumerate(A1_BASE_SENSORS):
            rec[c] = float(j)
        rows.append(rec)

    df = pd.DataFrame(rows)
    # Write a panel that matches C_73_9_18 labeling by construction
    out = tmp_path / "daily_with_split.csv"
    df.to_csv(out, index=False)
    return out


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)
def test_smoke_train_never_uses_test(tmp_path, monkeypatch):
    panel = _mini_panel(tmp_path)
    # Point resolve_path-relative artifacts under tmp by chdir? Better pass absolute-like via config
    # configs use resolve_path which forbids absolute — copy into project tmp under results
    rel_panel = Path("results") / "_tmp_test_panel" / "daily_with_split.csv"
    abs_panel = ROOT / rel_panel
    abs_panel.parent.mkdir(parents=True, exist_ok=True)
    abs_panel.write_bytes(panel.read_bytes())

    results_rel = "results/_tmp_test_runs"
    (ROOT / results_rel).mkdir(parents=True, exist_ok=True)

    cfg = {
        "run_status": "NON_PRODUCTION_SMOKE",
        "task": "A1",
        "model": "cnn_lstm",
        "architecture_name": "A1_CNN1D_LSTM_v1",
        "feature_cols": list(A1_BASE_SENSORS),
        "processed_data": str(rel_panel),
        "split_config": "configs/splits.yaml",
        "results_dir": results_rel,
        "seq_len": 5,
        "epochs": 2,
        "batch_size": 8,
        "learning_rate": 1e-3,
        "seed": 0,
        "device": "cpu",
        "n_filters_l1": 8,
        "n_filters_l2": 8,
        "kernel_size": 3,
        "lstm_units": 16,
        "lstm_layers": 1,
        "dense_units": 8,
    }
    out = train_a1_cnn_lstm(cfg)
    meta = out["run_meta"]
    assert meta["test_labels_accessed"] is False
    assert meta["run_status"] == "NON_PRODUCTION_SMOKE"
    assert meta["split_identifier"] == "C_73_9_18"
    run_dir = Path(out["run_dir"])
    for name in [
        "architecture.json",
        "run_meta.json",
        "feature_manifest.json",
        "sequence_layout.json",
        "training_history.csv",
        "checkpoint.pt",
        "smoke_test_summary.json",
    ]:
        assert (run_dir / name).exists(), name
    smoke = json.loads((run_dir / "smoke_test_summary.json").read_text())
    assert smoke["test_labels_accessed"] is False
    hist = pd.read_csv(run_dir / "training_history.csv")
    assert len(hist) == 2


def test_batch_from_real_panel_excludes_test_predictions():
    path = ROOT / "data/processed/daily_with_split.csv"
    if not path.exists():
        pytest.skip("processed panel missing")
    from src.data.a1_sequences import load_a1_panel

    df = load_a1_panel()
    df_tv = df[df.split.isin(["train", "val"])].copy()
    prep = fit_preprocessor_on_train(df_tv, A1_BASE_SENSORS)
    batch = build_a1_sequence_batch(
        df_tv,
        A1SequenceSpec(seq_len=10, splits_allowed=("train", "val")),
        preprocessor=prep,
    )
    assert "test" not in set(batch.splits)
    assert len(batch) > 0
