"""Reproducibility utilities."""

import random
import numpy as np
import torch

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
