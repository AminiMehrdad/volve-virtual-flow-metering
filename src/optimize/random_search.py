"""Random Search baseline under the same budget/search space as PSO."""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np

from src.optimize.pso import HPOResult
from src.optimize.search_space import sample_config


def run_random_search(
    search_space: Dict[str, Any],
    objective: Callable[[Dict[str, Any]], float],
    n_trials: int,
    seed: int,
) -> HPOResult:
    rng = np.random.default_rng(seed)
    history = []
    best_params: Dict[str, Any] = {}
    best_fitness = float("inf")
    for t in range(1, int(n_trials) + 1):
        cfg = sample_config(search_space, rng)
        fit = float(objective(cfg))
        if fit < best_fitness:
            best_fitness = fit
            best_params = dict(cfg)
        history.append(
            {
                "eval": t,
                "iter": t,
                "fitness": fit,
                "params": cfg,
                "best_so_far": best_fitness,
            }
        )
    return HPOResult(
        best_params=best_params,
        best_fitness=float(best_fitness),
        history=history,
        method="random",
        n_evals=int(n_trials),
    )
