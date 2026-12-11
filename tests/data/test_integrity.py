"""Raw manifest and reconciliation tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.integrity import load_raw_manifest, verify_raw_manifest
from src.utils.io import resolve_path


def test_raw_manifest_verifies():
    result = verify_raw_manifest()
    assert result["ok"] is True
    assert len(result["files"]) >= 1


def test_manifest_lists_expected_path():
    m = load_raw_manifest()
    paths = [f["path"] for f in m["files"]]
    assert "data/raw/Volve production data.xlsx" in paths


def test_reconciliation_file_if_present():
    path = resolve_path("outputs/RECONCILIATION.json")
    if not path.exists():
        return
    rec = json.loads(path.read_text())
    assert rec["n_raw"] == rec["n_kept"] + rec["n_dropped_unique"]
    assert rec["n_raw_equals_kept_plus_dropped"] is True
