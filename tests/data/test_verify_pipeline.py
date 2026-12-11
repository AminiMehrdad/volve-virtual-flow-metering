"""verify_pipeline must re-run from raw and reproduce processed hash (skip long baseline re-run in CI unit)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_verify_pipeline_prepare_only():
    rc = subprocess.call(
        [sys.executable, str(ROOT / "scripts" / "verify_pipeline.py"), "--skip-baselines"],
        cwd=str(ROOT),
    )
    assert rc == 0
    meta = json.loads((ROOT / "data" / "processed" / "metadata.json").read_text())
    assert meta.get("processed_content_hash")
    recon = meta["reconciliation"]
    assert recon["n_raw"] == recon["n_kept"] + recon["n_dropped_unique"]
