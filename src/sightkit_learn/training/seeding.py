"""Seeds for the random choices of one training run."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed the global Python, NumPy, and PyTorch random number generators.

    Parameters
    ----------
    seed : int
        Seed from 0 to 2**32 - 1, the range that NumPy accepts.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader_generator(seed: int) -> torch.Generator:
    """Create the random number generator of one training DataLoader.

    It is separate from the global generators, so the image order does not depend
    on how many random numbers the model uses.

    Parameters
    ----------
    seed : int
        Seed of the training run.

    Returns
    -------
    torch.Generator
        CPU generator for the image order and the seeds of the loader's workers.
    """
    return torch.Generator().manual_seed(seed)
