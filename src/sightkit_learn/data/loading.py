"""Shared Hydra construction for prepared PyTorch DataLoaders."""

from collections.abc import Callable
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader


def instantiate_dataloader(
    specification: DictConfig,
    *,
    collate_fn: Callable | None = None,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Instantiate a prepared loader, preserving its own collator and generator.

    Parameters
    ----------
    specification : DictConfig
        Hydra target containing the dataset, transforms, and loader settings.
    collate_fn : callable, optional
        Collator used only when the loader specification does not supply one.
    generator : torch.Generator, optional
        Random number generator for the sample order and worker seeds. Used only
        when the loader specification does not supply one.

    Returns
    -------
    DataLoader
        Loader with the dataset's native sample contract.
    """
    defaults: dict[str, Any] = {"collate_fn": collate_fn}
    if generator is not None:
        defaults["generator"] = generator
    return instantiate(
        specification,
        **{
            name: value for name, value in defaults.items() if name not in specification
        },
    )
