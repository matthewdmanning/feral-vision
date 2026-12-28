"""Requirements that a composed recipe must meet before it reads a Dataset."""

from __future__ import annotations

from typing import Any

# Channel counts that the built-in loader can decode every image to.
BUILT_IN_LOADER_CHANNELS = (1, 3)


def required_image_channels(cfg: Any) -> int:
    """Return the channel count that every training image must have.

    The model config declares it as ``model.details.in_channels``. The built-in
    loader converts images to it; a configured ``train.dataloader`` must deliver
    it.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``model`` and ``train``.

    Returns
    -------
    int
        Channels in each image: 1 for gray, 3 for RGB.

    Raises
    ------
    ValueError
        If the count is missing or not positive, or if the built-in loader
        cannot produce it.
    """
    details = getattr(cfg.model, "details", None)
    channels = getattr(details, "in_channels", None)
    if channels is None:
        raise ValueError(
            "model.details.in_channels is not set. Every model config must declare"
            " how many channels its input images have: 1 for gray, 3 for RGB."
        )
    if channels < 1:
        raise ValueError(f"model.details.in_channels must be positive, not {channels}")
    if (
        getattr(cfg.train, "dataloader", None) is None
        and channels not in BUILT_IN_LOADER_CHANNELS
    ):
        raise ValueError(
            f"model.details.in_channels is {channels}, but the built-in loader reads"
            " only 1 (gray) or 3 (RGB). Configure train.dataloader for other images."
        )
    return channels
