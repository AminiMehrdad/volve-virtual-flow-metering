"""
Particle Swarm Optimization with optional GDM stopping (threshold 0.005).

Fair comparison rules (must match Random Search / Optuna):
- same search space YAML
- same trial / evaluation budget
- fitness evaluated on VALIDATION only
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.optimize.search_space import decode_vector, dimension, sample_config, vectorize_config


@dataclass
class PSOConfig:
    n_particles: int = 8
    n_iters: int = 5
    w: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    use_gdm_stopping: bool = True
    gdm_threshold: float = 0.005
    seed: int = 0
    # Cap total objective evaluations for fair budget vs Random/Optuna
    max_evals: Optional[int] = None


@dataclass
class HPOResult:
    best_params: Dict[str, Any]
    best_fitness: float
    history: List[Dict[str, Any]] = field(default_factory=list)
    method: str = "pso"
    n_evals: int = 0


def global_difference_mean(particle_fitness: List[float]) -> float:
    f = np.asarray(particle_fitness, dtype=float)
    if len(f) < 2:
        return 0.0
    diffs = np.abs(f[:, None] - f[None, :])
    return float(diffs.mean())


def run_pso(
    search_space: Dict[str, Any],
    objective: Callable[[Dict[str, Any]], float],
    config: PSOConfig,
) -> HPOResult:
    """Minimize validation fitness. Objective must use validation metrics only."""
    rng = np.random.default_rng(config.seed)
    dim = dimension(search_space)
    if dim <= 0:
        raise ValueError("Search space has no tunable dimensions")

    max_evals = int(config.max_evals or (config.n_particles * config.n_iters))
    n_particles = min(int(config.n_particles), max_evals)

    positions = []
    velocities = rng.normal(0, 0.1, size=(n_particles, dim))
    personal_best_pos = []
    personal_best_fit = []
    history: List[Dict[str, Any]] = []
    n_evals = 0
    global_best_pos = None
    global_best_fit = float("inf")
    global_best_params: Dict[str, Any] = {}

    for i in range(n_particles):
        cfg = sample_config(search_space, rng)
        pos = vectorize_config(cfg, search_space)
        fit = float(objective(cfg))
        n_evals += 1
        positions.append(pos)
        personal_best_pos.append(pos.copy())
        personal_best_fit.append(fit)
        history.append(
            {
                "eval": n_evals,
                "iter": 0,
                "particle": i,
                "fitness": fit,
                "params": cfg,
                "best_so_far": min(personal_best_fit + [global_best_fit]),
            }
        )
        if fit < global_best_fit:
            global_best_fit = fit
            global_best_pos = pos.copy()
            global_best_params = dict(cfg)
        if n_evals >= max_evals:
            break

    positions = np.asarray(positions, dtype=float)
    personal_best_pos = np.asarray(personal_best_pos, dtype=float)
    assert global_best_pos is not None

    it = 0
    while n_evals < max_evals and it < config.n_iters:
        it += 1
        for i in range(len(positions)):
            if n_evals >= max_evals:
                break
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            velocities[i] = (
                config.w * velocities[i]
                + config.c1 * r1 * (personal_best_pos[i] - positions[i])
                + config.c2 * r2 * (global_best_pos - positions[i])
            )
            positions[i] = np.clip(positions[i] + velocities[i], 0.0, 1.0)
            cfg = decode_vector(positions[i], search_space)
            fit = float(objective(cfg))
            n_evals += 1
            if fit < personal_best_fit[i]:
                personal_best_fit[i] = fit
                personal_best_pos[i] = positions[i].copy()
            if fit < global_best_fit:
                global_best_fit = fit
                global_best_pos = positions[i].copy()
                global_best_params = dict(cfg)
            history.append(
                {
                    "eval": n_evals,
                    "iter": it,
                    "particle": i,
                    "fitness": fit,
                    "params": cfg,
                    "best_so_far": global_best_fit,
                }
            )
        gdm = global_difference_mean(list(personal_best_fit))
        if config.use_gdm_stopping and gdm < config.gdm_threshold and it > 1:
            break

    # Fill best_so_far monotonically in history
    best = float("inf")
    for row in history:
        best = min(best, float(row["fitness"]))
        row["best_so_far"] = best

    return HPOResult(
        best_params=global_best_params,
        best_fitness=float(global_best_fit),
        history=history,
        method="pso",
        n_evals=n_evals,
    )
