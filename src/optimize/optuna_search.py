"""
Optuna TPE baseline.

Why Optuna here:
- Standard Bayesian/TPE tuner used widely in ML papers
- Easy to fix the exact trial budget to match PSO / Random Search
- Logs best-so-far curves for fair comparison plots
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from src.optimize.pso import HPOResult
from src.optimize.search_space import suggest_optuna


def run_optuna_tpe(
    search_space: Dict[str, Any],
    objective: Callable[[Dict[str, Any]], float],
    n_trials: int,
    seed: int,
) -> HPOResult:
    try:
        import optuna
    except ImportError as e:
        raise ImportError("optuna is required for Optuna TPE HPO") from e

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history = []
    best_so_far = float("inf")

    def _obj(trial: "optuna.Trial") -> float:
        nonlocal best_so_far
        params = suggest_optuna(trial, search_space)
        fit = float(objective(params))
        best_so_far = min(best_so_far, fit)
        history.append(
            {
                "eval": trial.number + 1,
                "iter": trial.number + 1,
                "fitness": fit,
                "params": params,
                "best_so_far": best_so_far,
            }
        )
        return fit

    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(_obj, n_trials=int(n_trials))
    return HPOResult(
        best_params=dict(study.best_params),
        best_fitness=float(study.best_value),
        history=history,
        method="optuna_tpe",
        n_evals=int(n_trials),
    )
