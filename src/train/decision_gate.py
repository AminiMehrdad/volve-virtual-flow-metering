"""PSO gate. The written rule is docs/DECISION_GATE.md. This function implements that rule."""

from __future__ import annotations

from typing import Dict

import numpy as np


def evaluate_gate(
    network_macro_wape: float,
    reference_macro_wape: float,
    wells_won: int,
    ci_low: float,
    ci_high: float,
) -> Dict[str, object]:
    """Return whether the pre-declared PSO gate passes.

    The paired interval is for mean(|e_network| - |e_reference|) on the pooled
    validation days. A gain requires that interval to lie entirely below zero.
    """
    beats = float(network_macro_wape) < float(reference_macro_wape)
    wells_ok = int(wells_won) >= 3
    finite = np.isfinite(ci_low) and np.isfinite(ci_high)
    ci_below = bool(finite and float(ci_high) < 0.0)
    return {
        "beats_reference_macro_wape": bool(beats),
        "wells_won": int(wells_won),
        "wells_required": 3,
        "ci_excludes_zero_and_lies_below_zero": ci_below,
        "proceed_to_pso": bool(beats and wells_ok and ci_below),
    }
