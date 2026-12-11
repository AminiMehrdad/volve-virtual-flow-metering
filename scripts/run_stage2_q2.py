#!/usr/bin/env python3
"""Q2: PSO, random search, Optuna TPE, and the fixed default. Equal evaluation cap. No test."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.model_images import load_panel_for_models
from src.data.stage2_sets import prepare_evaluation
from src.optimize.pso import PSOConfig, run_pso
from src.optimize.search_space import sample_config, suggest_optuna
from src.train.metric_policy import (
    split_error_row,
    block_bootstrap_mean_ci,
    format_skill,
    macro_wape,
    paired_abs_diff,
    skill,
    wape,
)
from src.train.stage1b import chronological_masks
from src.train.stage2_fit import _xgb, device_of, predict_network, run_plain
from src.utils.io import require_git_state, save_json

PLAN_COMMIT = "b9c98e6da77e8bba54c746c410f9b4c2da537e23"
SETS = ("A1", "P")
SEEDS = (0, 1, 2, 3, 4)
N_EVALS = 12
EPOCHS = 15
METHODS = ("pso", "random", "optuna_tpe", "fixed_default")
CNN_SPACE = {
    "parameters": {
        "learning_rate": {"type": "float", "low": 1e-4, "high": 3e-3, "log": True},
        "lstm_units": {"type": "int", "low": 32, "high": 128},
        "dense_units": {"type": "int", "low": 32, "high": 128},
        "dropout": {"type": "float", "low": 0.0, "high": 0.3},
        "batch_size": {"type": "categorical", "choices": [32, 64]},
    }
}
XGB_SPACE = {
    "parameters": {
        "n_estimators": {"type": "int", "low": 50, "high": 300},
        "max_depth": {"type": "int", "low": 2, "high": 6},
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
        "subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
        "min_child_weight": {"type": "int", "low": 1, "high": 10},
    }
}
CNN_DEFAULT = {"learning_rate": 0.000938, "lstm_units": 64, "dense_units": 64, "dropout": 0.0, "batch_size": 64}
XGB_DEFAULT = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
}


def _plan_ok() -> None:
    from src.utils.io import assert_stage2_plan

    assert_stage2_plan()


def _plain_config(hp, device):
    return {
        "device": device,
        "max_epochs": EPOCHS,
        "patience": 0,
        "batch_size": int(hp.get("batch_size", 64)),
        "learning_rate": float(hp.get("learning_rate", 0.000938)),
        "weight_decay": 0.0,
    }


def _inner_fitness(kind, hp, train, seed, fit_mask, hold_mask, device):
    """One full train on the first 85 percent. Fitness is the inner holdout, never validation."""
    started = time.perf_counter()
    if kind == "cnn2d_lstm":
        cfg = _plain_config(hp, device)
        net, _ = run_plain("cnn2d_lstm", train, train.y, np.flatnonzero(fit_mask), cfg, seed, hp)
        pred = predict_network(net, train, device_of(cfg), np.flatnonzero(hold_mask))
        fitness = macro_wape(train.y[hold_mask], pred, train.wells[hold_mask])
    else:
        from src.data.stage2_sets import design_matrix

        model = _xgb(hp, seed)
        x = design_matrix(train)
        model.fit(x[fit_mask], train.y[fit_mask])
        fitness = macro_wape(train.y[hold_mask], model.predict(x[hold_mask]), train.wells[hold_mask])
    return float(fitness), time.perf_counter() - started


def _refit_validation(kind, hp, train, val, seed, device, test):
    """One refit on every training date. The search does not see validation or test."""
    started = time.perf_counter()
    if kind == "cnn2d_lstm":
        cfg = _plain_config(hp, device)
        final, _ = run_plain("cnn2d_lstm", train, train.y, np.arange(len(train)), cfg, seed, hp)
        dev = device_of(cfg)
        train_pred = predict_network(final, train, dev)
        val_pred = predict_network(final, val, dev)
        test_pred = predict_network(final, test, dev)
    else:
        from src.data.stage2_sets import design_matrix

        final = _xgb(hp, seed)
        final.fit(design_matrix(train), train.y)
        train_pred = np.asarray(final.predict(design_matrix(train)), dtype=float)
        val_pred = np.asarray(final.predict(design_matrix(val)), dtype=float)
        test_pred = np.asarray(final.predict(design_matrix(test)), dtype=float)
    scored = tuple(np.asarray(block, dtype=float).ravel() for block in (train_pred, val_pred, test_pred))
    return scored, time.perf_counter() - started


def _search(method, kind, space, train, val, test, seed, fit_mask, hold_mask, device):
    history = []
    best_fit = float("inf")
    best_hp = None

    def evaluate(hp):
        nonlocal best_fit, best_hp
        fitness, elapsed = _inner_fitness(kind, hp, train, seed, fit_mask, hold_mask, device)
        if fitness < best_fit:
            best_fit, best_hp = fitness, dict(hp)
        history.append({"fitness": fitness, "seconds": elapsed, "params": hp})
        history[-1]["best_so_far"] = min(row["fitness"] for row in history)
        return fitness

    if method == "fixed_default":
        hp = dict(CNN_DEFAULT if kind == "cnn2d_lstm" else XGB_DEFAULT)
        evaluate(hp)
    elif method == "random":
        rng = np.random.default_rng(seed)
        for _ in range(N_EVALS):
            evaluate(sample_config(space, rng))
    elif method == "optuna_tpe":
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            return evaluate(suggest_optuna(trial, space))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=N_EVALS)
    elif method == "pso":
        run_pso(
            space,
            evaluate,
            PSOConfig(
                n_particles=4,
                n_iters=3,
                w=0.7,
                c1=1.5,
                c2=1.5,
                use_gdm_stopping=True,
                gdm_threshold=0.005,
                seed=seed,
                max_evals=N_EVALS,
            ),
        )
    else:
        raise KeyError(method)
    (train_pred, val_pred, test_pred), final_seconds = _refit_validation(kind, best_hp, train, val, seed, device, test)
    return {
        "history": history,
        "best_params": best_hp,
        "best_fitness": best_fit,
        "n_evals": len(history),
        "final_seconds": final_seconds,
        "train_pred": train_pred,
        "val_pred": val_pred,
        "test_pred": test_pred,
    }


def _figure(history_df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (info, kind) in zip(axes.ravel(), (("A1", "cnn2d_lstm"), ("A1", "xgboost"), ("P", "cnn2d_lstm"), ("P", "xgboost"))):
        block = history_df.loc[(history_df["information_set"] == info) & (history_df["model"] == kind)]
        for method, group in block.groupby("method"):
            curves = []
            for _, rep in group.groupby("seed"):
                ordered = rep.sort_values("eval")
                curves.append(ordered["best_so_far"].to_numpy())
            length = max(len(c) for c in curves)
            padded = np.vstack([np.pad(c, (0, length - len(c)), mode="edge") for c in curves])
            xs = np.arange(1, length + 1)
            ax.plot(xs, padded.mean(axis=0), label=method)
        ax.set_title(f"{info} {kind}")
        ax.set_xlabel("evaluation")
        ax.set_ylabel("best inner WAPE")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    _plan_ok()
    git = require_git_state()
    root = Path("outputs/stage2/q2")
    ckpt = root / "checkpoints" / git["git_commit"]
    ckpt.mkdir(parents=True, exist_ok=True)
    panel = load_panel_for_models()
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    rows = []
    hist_rows = []
    preds = {}
    split_bank = {}
    targets = {}
    for name in SETS:
        batches = prepare_evaluation(panel, name)
        train, val, test = batches["train"], batches["val"], batches["test"]
        targets[name] = {"train": train, "validation": val, "test": test}
        fit_mask, hold_mask, hold_info = chronological_masks(train.dates, 0.15)
        save_json(hold_info, ckpt / f"{name}_holdout.json")
        print(f"Q2 {name} holdout {hold_info}", flush=True)
        for kind, space in (("cnn2d_lstm", CNN_SPACE), ("xgboost", XGB_SPACE)):
            for method in METHODS:
                for seed in SEEDS:
                    path = ckpt / f"{name}_{kind}_{method}_seed{seed}.json"
                    pred_path = ckpt / f"{name}_{kind}_{method}_seed{seed}.npy"
                    split_path = ckpt / f"{name}_{kind}_{method}_seed{seed}_splits.npz"
                    if path.exists() and pred_path.exists() and split_path.exists():
                        payload = json.loads(path.read_text())
                        val_pred = np.load(pred_path)
                        saved = np.load(split_path)
                        train_pred, test_pred = saved["train"], saved["test"]
                    else:
                        print(f"  {kind} {method} seed {seed}", flush=True)
                        payload = _search(method, kind, space, train, val, test, seed, fit_mask, hold_mask, device)
                        train_pred = payload.pop("train_pred")
                        val_pred = payload.pop("val_pred")
                        test_pred = payload.pop("test_pred")
                        path.write_text(json.dumps(payload, default=float))
                        np.save(pred_path, val_pred)
                        np.savez(split_path, train=train_pred, val=val_pred, test=test_pred)
                    preds[(name, kind, method)] = preds.get((name, kind, method), []) + [val_pred]
                    for split_name, block in (("train", train_pred), ("validation", val_pred), ("test", test_pred)):
                        split_bank.setdefault((name, kind, method, split_name), []).append(block)
                    mae = float(np.mean(np.abs(val_pred - val.y)))
                    rows.append(
                        {
                            "information_set": name,
                            "model": kind,
                            "method": method,
                            "seed": seed,
                            "val_wape": wape(val.y, val_pred),
                            "val_mae": mae,
                            "macro_wape": macro_wape(val.y, val_pred, val.wells),
                            "n_evals": payload["n_evals"],
                            "seconds": float(sum(step["seconds"] for step in payload["history"])),
                            "best_fitness": payload["best_fitness"],
                        }
                    )
                    for i, step in enumerate(payload["history"], start=1):
                        hist_rows.append(
                            {
                                "information_set": name,
                                "model": kind,
                                "method": method,
                                "seed": seed,
                                "eval": i,
                                "fitness": step["fitness"],
                                "best_so_far": step["best_so_far"],
                                "seconds": step["seconds"],
                            }
                        )
        # keep y for the paired interval
        preds[(name, "y")] = val.y
        preds[(name, "wells")] = val.wells
        preds[(name, "dates")] = val.dates
    table = pd.DataFrame(rows)
    history = pd.DataFrame(hist_rows)
    root.mkdir(parents=True, exist_ok=True)
    table.to_csv(root / "repetitions.csv", index=False)
    history.to_csv(root / "best_so_far.csv", index=False)
    _figure(history, root / "figures" / "best_so_far.png")
    summary, paired, beats = _aggregate(table, preds)
    summary.to_csv(root / "summary.csv", index=False)
    paired.to_csv(root / "paired.csv", index=False)
    beats.to_csv(root / "pso_versus.csv", index=False)
    error_rows = []
    for (info, kind, method, split_name), blocks in split_bank.items():
        batch = targets[info][split_name]
        mean_pred = np.mean(np.stack(blocks, axis=0), axis=0)
        error_rows.append(split_error_row("stage2_q2", f"{info}/{method}", kind, split_name, batch.y, mean_pred))
    error_table = pd.DataFrame(error_rows).sort_values(["information_set", "model", "split"])
    error_table.to_csv(root / "error_metrics.csv", index=False)
    _markdown(root / "Q2.md", git, summary, paired, beats)
    save_json(
        {
            "git_commit": git["git_commit"],
            "clean_tree": git["clean_tree"],
            "plan_commit": PLAN_COMMIT,
            "test_scored": False,
            "error_metrics": "MAE, MSE, RMSE, and R2 on train, validation, and test. Test was not used to choose a hyperparameter.",
            "n_evals_cap": N_EVALS,
            "epochs_per_evaluation": EPOCHS,
            "fitness": "macro WAPE on the last 15 percent of training dates",
            "gdm_threshold": 0.005,
            "claim": "comparison of tuning methods, not a claim that a network beats XGBoost",
        },
        root / "run_meta.json",
    )
    print("Q2 done", flush=True)


def _aggregate(table, preds):
    summary_rows = []
    for (name, kind, method), group in table.groupby(["information_set", "model", "method"]):
        summary_rows.append(
            {
                "information_set": name,
                "model": kind,
                "method": method,
                "val_wape_mean": float(group["macro_wape"].mean()),
                "val_wape_std": float(group["macro_wape"].std(ddof=1)),
                "val_mae_mean": float(group["val_mae"].mean()),
                "val_mae_std": float(group["val_mae"].std(ddof=1)),
                "n_evals_mean": float(group["n_evals"].mean()),
                "seconds_mean": float(group["seconds"].mean()),
            }
        )
    paired_rows = []
    for name in SETS:
        y, wells, dates = preds[(name, "y")], preds[(name, "wells")], preds[(name, "dates")]
        for method in METHODS:
            net = np.mean(np.stack(preds[(name, "cnn2d_lstm", method)], axis=0), axis=0)
            tree = np.mean(np.stack(preds[(name, "xgboost", method)], axis=0), axis=0)
            ci = block_bootstrap_mean_ci(paired_abs_diff(y, net, tree), wells, dates, 14, 1000, 0)
            paired_rows.append(
                {
                    "information_set": name,
                    "method": method,
                    "network_macro_wape": macro_wape(y, net, wells),
                    "xgboost_macro_wape": macro_wape(y, tree, wells),
                    "paired_mae_diff": ci["point"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "skill_macro": format_skill(skill(macro_wape(y, net, wells), macro_wape(y, tree, wells))),
                    "label": "tuned network versus tuned XGBoost, same method and information set",
                }
            )
    beat_rows = []
    for name in SETS:
        for kind in ("cnn2d_lstm", "xgboost"):
            block = table.loc[(table["information_set"] == name) & (table["model"] == kind)]
            pso = block.loc[block["method"] == "pso"].set_index("seed")["macro_wape"]
            for other in ("random", "optuna_tpe"):
                alt = block.loc[block["method"] == other].set_index("seed")["macro_wape"]
                wins = int(sum(pso.loc[s] < alt.loc[s] for s in SEEDS))
                beat_rows.append(
                    {
                        "information_set": name,
                        "model": kind,
                        "comparison": f"pso_vs_{other}",
                        "repetitions_strictly_lower": wins,
                        "pso_beats": wins >= 3,
                        "mean_wape_difference": float(np.mean([pso.loc[s] - alt.loc[s] for s in SEEDS])),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows), pd.DataFrame(beat_rows)


def _markdown(path, git, summary, paired, beats) -> None:
    path.write_text(
        "\n".join(
            [
                "# Q2 validation",
                "",
                "Same search space, same fitness, and a hard cap of 12 evaluations for PSO, random search, and Optuna. "
                "The fixed default is one evaluation. GDM at 0.005 may stop PSO early. "
                "This is a comparison of tuning methods. It is not a claim that a network beats XGBoost.",
                f"git_commit `{git['git_commit']}`. clean_tree `{git['clean_tree']}`. Plan `{PLAN_COMMIT}`. "
                "Test was not used to choose a hyperparameter. MAE, MSE, RMSE, and R² are in `error_metrics.csv`.",
                "",
                "## Mean ± std across five repetitions",
                "",
                summary.to_csv(index=False),
                "",
                "## Tuned network versus tuned XGBoost",
                "",
                paired.to_csv(index=False),
                "",
                "## Does PSO beat random search or Optuna?",
                "",
                "A win is a strictly lower validation macro WAPE on at least 3 of 5 repetitions.",
                "",
                beats.to_csv(index=False),
                "",
            ]
        )
    )


if __name__ == "__main__":
    main()
