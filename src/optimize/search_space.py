"""Shared search-space sampling for fair PSO / Random / Optuna comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def _bounds(spec: Dict[str, Any]) -> Tuple[float, float]:
    return float(spec["low"]), float(spec["high"])


def sample_param(name: str, spec: Dict[str, Any], rng: np.random.Generator) -> Any:
    t = str(spec.get("type", "float"))
    if t == "fixed":
        return spec["value"]
    if t == "categorical":
        choices = list(spec["choices"])
        return choices[int(rng.integers(0, len(choices)))]
    if t == "int":
        lo, hi = int(spec["low"]), int(spec["high"])
        return int(rng.integers(lo, hi + 1))
    if t == "float":
        lo, hi = _bounds(spec)
        if spec.get("log"):
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return float(rng.uniform(lo, hi))
    raise ValueError(f"Unknown param type {t} for {name}")


def sample_config(space: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    params = space.get("parameters") or space
    out: Dict[str, Any] = {}
    for name, spec in params.items():
        if not isinstance(spec, dict):
            continue
        out[name] = sample_param(name, spec, rng)
    return out


def vectorize_config(cfg: Dict[str, Any], space: Dict[str, Any]) -> np.ndarray:
    """Map a sampled config to a continuous vector in [0,1]^d for PSO."""
    params = space.get("parameters") or space
    vec = []
    for name, spec in params.items():
        if not isinstance(spec, dict) or spec.get("type") == "fixed":
            continue
        t = str(spec.get("type"))
        val = cfg[name]
        if t == "categorical":
            choices = list(spec["choices"])
            idx = choices.index(val)
            vec.append(idx / max(len(choices) - 1, 1))
        elif t == "int":
            lo, hi = int(spec["low"]), int(spec["high"])
            vec.append((int(val) - lo) / max(hi - lo, 1))
        elif t == "float":
            lo, hi = _bounds(spec)
            if spec.get("log"):
                vec.append((np.log(float(val)) - np.log(lo)) / (np.log(hi) - np.log(lo)))
            else:
                vec.append((float(val) - lo) / max(hi - lo, 1e-12))
        else:
            raise ValueError(t)
    return np.asarray(vec, dtype=float)


def decode_vector(vec: np.ndarray, space: Dict[str, Any]) -> Dict[str, Any]:
    params = space.get("parameters") or space
    out: Dict[str, Any] = {}
    i = 0
    for name, spec in params.items():
        if not isinstance(spec, dict):
            continue
        t = str(spec.get("type"))
        if t == "fixed":
            out[name] = spec["value"]
            continue
        u = float(np.clip(vec[i], 0.0, 1.0))
        i += 1
        if t == "categorical":
            choices = list(spec["choices"])
            idx = int(np.round(u * (len(choices) - 1)))
            out[name] = choices[idx]
        elif t == "int":
            lo, hi = int(spec["low"]), int(spec["high"])
            out[name] = int(np.round(lo + u * (hi - lo)))
        elif t == "float":
            lo, hi = _bounds(spec)
            if spec.get("log"):
                out[name] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
            else:
                out[name] = float(lo + u * (hi - lo))
        else:
            raise ValueError(t)
    return out


def dimension(space: Dict[str, Any]) -> int:
    params = space.get("parameters") or space
    return sum(
        1
        for spec in params.values()
        if isinstance(spec, dict) and spec.get("type") != "fixed"
    )


def suggest_optuna(trial: Any, space: Dict[str, Any]) -> Dict[str, Any]:
    params = space.get("parameters") or space
    out: Dict[str, Any] = {}
    for name, spec in params.items():
        if not isinstance(spec, dict):
            continue
        t = str(spec.get("type"))
        if t == "fixed":
            out[name] = spec["value"]
        elif t == "categorical":
            out[name] = trial.suggest_categorical(name, list(spec["choices"]))
        elif t == "int":
            out[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif t == "float":
            out[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        else:
            raise ValueError(t)
    return out
