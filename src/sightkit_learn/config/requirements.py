"""Requirements that a composed recipe must meet before it reads a Dataset."""

from __future__ import annotations

from typing import Any

from sightkit_learn.config.schema import ImageFit
from sightkit_learn.data.annotations import Annotation, BBoxAnnotation, MaskAnnotation
from sightkit_learn.tasks import TRAINING_TASKS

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


def used_annotation_types(cfg: Any) -> tuple[type[Annotation], ...] | None:
    """Return the annotation types that the built-in loader reads for a recipe.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train`` and ``data``.

    Returns
    -------
    tuple[type[Annotation], ...] or None
        Boxes for detection and for classification crops, masks for semantic
        segmentation, and boxes too when they choose the crop. ``None`` means
        that the task has no rule, so every annotation is read.
    """
    task = TRAINING_TASKS[cfg.train.task]
    crops = ImageFit(cfg.data.fit) is ImageFit.crop_to_box
    if task == "detection" or (task == "classification" and crops):
        return (BBoxAnnotation,)
    if task == "semantic_segmentation":
        return (MaskAnnotation, BBoxAnnotation) if crops else (MaskAnnotation,)
    return None
