"""Reproducible seeding for Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random
from typing import Optional


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch. Call at the start of every run."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # May reduce speed on H200; prefer reproducibility for paper tables.
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                # Not all ops support deterministic mode; log in caller if needed.
                pass
    except ImportError:
        pass


def make_generator(seed: int) -> Optional["torch.Generator"]:
    try:
        import torch

        g = torch.Generator()
        g.manual_seed(seed)
        return g
    except ImportError:
        return None
