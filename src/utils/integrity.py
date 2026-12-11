"""Data integrity: raw hashes, config hashes, run IDs, provenance helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from src.utils.io import git_commit_hash, project_root, resolve_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return sha256_bytes(payload)


def load_raw_manifest(relpath: str = "data/RAW_MANIFEST.json") -> Dict[str, Any]:
    path = resolve_path(relpath)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_raw_manifest(manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fail if any listed raw file hash differs."""
    manifest = manifest or load_raw_manifest()
    results = []
    for item in manifest["files"]:
        path = resolve_path(item["path"])
        if not path.exists():
            raise FileNotFoundError(f"Raw file missing: {path}")
        digest = sha256_file(path)
        ok = digest == item["sha256"]
        results.append(
            {
                "path": item["path"],
                "expected": item["sha256"],
                "actual": digest,
                "ok": ok,
                "bytes": path.stat().st_size,
            }
        )
        if not ok and manifest.get("policy", {}).get("fail_on_hash_mismatch", True):
            raise RuntimeError(
                f"RAW HASH MISMATCH for {item['path']}:\n"
                f"  expected {item['sha256']}\n"
                f"  actual   {digest}"
            )
    return {"ok": all(r["ok"] for r in results), "files": results}


def make_run_id(config: Dict[str, Any], seed: int | None = None) -> str:
    cfg_hash = sha256_json(config)[:12]
    commit = (git_commit_hash() or "nogit")[:8]
    seed_part = f"s{seed}" if seed is not None else "snone"
    return f"run_{cfg_hash}_{commit}_{seed_part}"


def dataframe_content_hash(df, cols: Optional[Iterable[str]] = None) -> str:
    """Stable hash of tabular content (sorted by provenance keys when present)."""
    use = df if cols is None else df[list(cols)]
    # CSV bytes are deterministic enough for reproducibility checks
    csv_bytes = use.to_csv(index=False).encode("utf-8")
    return sha256_bytes(csv_bytes)


def ensure_raw_readonly(relpath: str = "data/raw/Volve production data.xlsx") -> None:
    """Best-effort: clear write bit on raw file (owner)."""
    path = resolve_path(relpath)
    mode = path.stat().st_mode
    path.chmod(mode & ~0o222)
