#!/usr/bin/env python
"""
Task A1 temporal few-shot adaptation experiment CLI.

Scientific protocol is locked (see docs/TASK_A1_FEWSHOT_PROTOCOL.md).

By default this script REFUSES to run. Pass --execute explicitly to launch
the full experiment. Prefer running tests against src.train.fewshot_runner
with synthetic fixtures before any production execution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train.fewshot_runner import load_fewshot_config, run_fewshot_experiment
from src.utils.io import resolve_path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Task A1 few-shot experiment runner")
    p.add_argument(
        "--config",
        default="configs/task_a1_fewshot.yaml",
        help="Path to few-shot config YAML",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Required to run the full experiment on production data",
    )
    p.add_argument(
        "--dry-run-checks",
        action="store_true",
        help="Load config and validate path/policy only; do not train or write outputs",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_fewshot_config(args.config)

    if args.dry_run_checks:
        data_path = resolve_path(cfg["processed_data"])
        print(f"config_ok processed_data={data_path} exists={data_path.exists()}")
        print(f"select_method_on={cfg.get('select_method_on')}")
        print(f"budgets={cfg.get('calendar_budgets_days')} modes={cfg.get('evaluation_modes')}")
        print("dry-run-checks complete; experiment NOT executed")
        return 0

    if not args.execute:
        print(
            "Refusing to run: pass --execute to launch the full few-shot experiment.\n"
            "Protocol remains locked. Experiment was NOT executed.",
            file=sys.stderr,
        )
        return 2

    result = run_fewshot_experiment(cfg, execute=True)
    print(f"wrote outputs to {result['out_dir']}")
    print(f"run_id={result['meta']['run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
