"""Path helpers, config loading, and run artifact I/O."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def project_root() -> Path:
    """Return repository root (directory containing environment.yml)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(rel: str | Path) -> Path:
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {p}")
    return (project_root() / p).resolve()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = resolve_path(path) if not Path(path).is_absolute() else Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def git_commit_hash() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root(),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def git_state() -> Dict[str, Any]:
    """Commit and cleanliness of tracked files.

    Untracked outputs and gitignored data do not flip ``clean_tree``. A result
    is reproducible only when ``git_commit`` is set and ``clean_tree`` is true.
    """
    commit = git_commit_hash()
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=project_root(),
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        dirty = None
    return {
        "git_commit": commit,
        "clean_tree": bool(commit) and dirty == "",
        "tracked_status": "" if dirty is None else dirty,
    }


def require_git_state() -> Dict[str, Any]:
    state = git_state()
    if not state["git_commit"]:
        raise RuntimeError("git_commit is null. Commit the sources before producing a result file.")
    if not state["clean_tree"]:
        raise RuntimeError("Tracked tree is dirty:\n" + state["tracked_status"])
    return state


# Text of docs/STAGE2_PLAN.md at pre-registration commit b9c98e6.
# A new GitHub history will not contain that commit object. The lock is the file bytes.
STAGE2_PLAN_COMMIT = "b9c98e6da77e8bba54c746c410f9b4c2da537e23"
STAGE2_PLAN_SHA256 = "be57f02ab40ceb7f6bf358626be9de6445af87f19a836b5dbda78b6c6d15e330"


def assert_stage2_plan() -> str:
    """Refuse to run Stage 2 if the pre-registered plan text was edited."""
    import hashlib

    path = project_root() / "docs" / "STAGE2_PLAN.md"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != STAGE2_PLAN_SHA256:
        raise RuntimeError(
            "docs/STAGE2_PLAN.md does not match the pre-registered text "
            f"from commit {STAGE2_PLAN_COMMIT}."
        )
    return STAGE2_PLAN_COMMIT


def new_run_dir(results_dir: str | Path, experiment_name: str) -> Path:
    root = resolve_path(results_dir) if not Path(results_dir).is_absolute() else Path(results_dir)
    run_dir = root / "runs" / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
