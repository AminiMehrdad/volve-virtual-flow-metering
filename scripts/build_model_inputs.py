#!/usr/bin/env python3
"""
Materialize train-only Tab2Img layouts and prove every model can be built.

Writes JSON under outputs/model_inputs/. Does not train. Does not score Test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.model_images import ARM_FEATURES, build_tensors, fit_imaging, load_panel_for_models
from src.models.suite import architecture_catalog
from src.utils.io import save_json


def _shapes(tensors) -> dict:
    return {
        "n": len(tensors),
        "cnn_images": list(tensors.cnn_images.shape),
        "sequence_images": list(tensors.sequence_images.shape),
        "sequence_vectors": list(tensors.sequence_vectors.shape),
        "tabular": list(tensors.tabular.shape),
        "y": list(tensors.y.shape),
    }


def main() -> None:
    panel = load_panel_for_models()
    out_dir = ROOT / "outputs" / "model_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"arms": {}, "note": "Layouts fit on train only. Test tensors are not built."}
    for arm in ARM_FEATURES:
        spec = fit_imaging(panel, arm)
        train = build_tensors(panel, spec, "train", target_mode="oil")
        val = build_tensors(panel, spec, "val", target_mode="oil")
        residual = build_tensors(panel, spec, "val", target_mode="residual")
        catalog = architecture_catalog(spec)
        payload = {
            "layout": spec.to_dict(),
            "architectures": catalog,
            "train_shapes": _shapes(train),
            "val_shapes": _shapes(val),
            "val_residual_n": len(residual),
            "prediction_dates_max_train": str(train.dates.max()) if len(train) else None,
            "prediction_dates_min_val": str(val.dates.min()) if len(val) else None,
        }
        save_json(payload, out_dir / f"{arm}.json")
        summary["arms"][arm] = {
            "side": spec.side,
            "n_features": len(spec.feature_columns),
            "train_n": len(train),
            "val_n": len(val),
        }
        print(
            f"{arm}: features={len(spec.feature_columns)} side={spec.side} "
            f"train={len(train)} val={len(val)}"
        )
    save_json(summary, out_dir / "summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
