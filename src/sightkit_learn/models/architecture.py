"""Architecture facts read from a model built on PyTorch's meta device.

A meta-device build creates every layer but no weight data, so it costs
milliseconds and a few megabytes, yet it still runs the model's constructor
code. Only build models from installed libraries or this repository's own code,
never from code downloaded at inspection time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from omegaconf import OmegaConf
from torch import nn

from sightkit_learn.config.schema import ArchitectureDetails


def meta_build(builder: Callable[[], nn.Module]) -> nn.Module:
    """Use this function to construct a model on the meta device, with layers but no weight data."""
    with torch.device("meta"):
        return builder()


def _first_in_channels(model: nn.Module) -> int | None:
    for module in model.modules():
        if isinstance(module, nn.modules.lazy.LazyModuleMixin):
            return None  # lazy layers learn their input size from the first batch
        if isinstance(module, nn.modules.conv._ConvNd):
            return module.in_channels
        if isinstance(module, nn.Linear):
            return module.in_features
    return None


def _known_head(model: nn.Module) -> dict[str, int]:
    """Use this function to read class and keypoint sizes from heads TorchVision models are known to have."""
    sizes: dict[str, int] = {}
    roi_heads = getattr(model, "roi_heads", None)
    box_predictor = getattr(roi_heads, "box_predictor", None)
    cls_score = getattr(box_predictor, "cls_score", None)
    if isinstance(cls_score, nn.Linear):
        sizes["classes"] = cls_score.out_features
    keypoints = getattr(
        getattr(roi_heads, "keypoint_predictor", None), "kps_score_lowres", None
    )
    if isinstance(keypoints, nn.modules.conv._ConvNd):
        sizes["keypoints"] = keypoints.out_channels
    classifier = getattr(model, "classifier", None)
    if "classes" not in sizes and isinstance(classifier, nn.Sequential):
        last = classifier[-1]
        if isinstance(last, nn.modules.conv._ConvNd):
            sizes["classes"] = last.out_channels
    return sizes


def module_details(model: nn.Module) -> dict[str, Any]:
    """Use this function to read architecture facts from a built model's layers.

    Returns
    -------
    dict[str, Any]
        ``in_channels`` from the first convolution or linear layer,
        ``num_params``, and ``output_size``: ``classes`` and ``keypoints`` from
        known TorchVision heads or, when none matched, ``out_features`` from
        the last linear layer. Missing facts are left out; lazy layers leave
        ``in_channels`` and ``num_params`` unknown until a first batch.
    """
    parameters = list(model.parameters())
    details: dict[str, Any] = {}
    if not any(
        isinstance(parameter, nn.parameter.UninitializedParameter)
        for parameter in parameters
    ):
        details["num_params"] = sum(parameter.numel() for parameter in parameters)
    in_channels = _first_in_channels(model)
    if in_channels is not None:
        details["in_channels"] = in_channels
    sizes = _known_head(model)
    if not sizes:
        linears = [
            module for module in model.modules() if isinstance(module, nn.Linear)
        ]
        if linears:
            sizes["out_features"] = linears[-1].out_features
    if sizes:
        details["output_size"] = sizes
    return details


def _accepts_size(model: nn.Module, channels: int, height: int, width: int) -> bool:
    """Use this function to run a meta-device model on one image and report whether it accepts the size.

    Only the errors that installed models raise for a wrong size are caught:
    ``AssertionError`` (TorchVision ViT), ``ValueError`` (Transformers ViT) and
    ``RuntimeError`` (a reshape or layer that does not fit, as in MaxViT). There is
    no way to ask a model first. ``RuntimeError`` also covers operations that the
    meta device cannot run, as in Faster R-CNN.
    """
    image = torch.zeros(1, channels, height, width, device="meta")
    try:
        with torch.no_grad():
            model(image)
    except (AssertionError, RuntimeError, ValueError):
        return False
    return True


def input_size_details(model: nn.Module, details: Mapping[str, Any]) -> dict[str, Any]:
    """Use this function to find out whether a meta-device model accepts only its own input size.

    Runs the model at ``input_size`` and at double that size. The model is left in
    evaluation mode, because batch normalization rejects a single training image.

    Parameters
    ----------
    model : nn.Module
        Model from :func:`meta_build` that takes one image batch.
    details : Mapping[str, Any]
        Facts gathered so far; ``in_channels`` and ``input_size`` are read.

    Returns
    -------
    dict[str, Any]
        ``fixed_input_size``: False when both sizes run, True when only
        ``input_size`` does. Empty, meaning unknown, when ``input_size`` itself
        does not run or when either fact is missing.
    """
    channels, size = details.get("in_channels"), details.get("input_size")
    if channels is None or size is None:
        return {}
    height, width = size
    model.eval()
    if not _accepts_size(model, channels, height, width):
        return {}
    return {
        "fixed_input_size": not _accepts_size(model, channels, 2 * height, 2 * width)
    }


def check_image_size(details: Any, image_size: int) -> None:
    """Use this function to check a square image size against a model's recorded size facts.

    Parameters
    ----------
    details : Any
        ``model.details``: an :class:`~sightkit_learn.config.schema.ArchitectureDetails`,
        a config node or mapping of that shape, or ``None``. Unknown facts are ignored.
    image_size : int
        Height and width of every image.

    Raises
    ------
    ValueError
        If the model accepts only another size, needs larger images, or needs sides
        that are a multiple of ``size_divisor``.
    """
    if details is None:
        return
    # Merging onto the schema reads mappings too, and rejects misspelled facts.
    facts: Any = OmegaConf.merge(OmegaConf.structured(ArchitectureDetails), details)
    size, smallest = facts.input_size, facts.min_input_size
    if (
        facts.fixed_input_size
        and size is not None
        and any(side != image_size for side in size)
    ):
        raise ValueError(
            f"image size {image_size} breaks model.details.fixed_input_size: the model"
            f" accepts only input_size {list(size)} (height, width)"
        )
    if smallest is not None and image_size < max(smallest):
        raise ValueError(
            f"image size {image_size} is below model.details.min_input_size"
            f" {list(smallest)} (height, width)"
        )
    if facts.size_divisor is not None and image_size % facts.size_divisor:
        raise ValueError(
            f"image size {image_size} is not a multiple of model.details.size_divisor"
            f" {facts.size_divisor}"
        )


def _size(value: Any) -> list[int] | None:
    if value is None:
        return None
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if len(values) == 1:
        values = values * 2
    return [int(item) for item in values[:2]]


def torchvision_weight_details(weights_enum: Any) -> dict[str, Any]:
    """Use this function to read class, keypoint and input-size facts from a TorchVision weights enum.

    Reads ``meta`` and ``transforms()`` of the default weights, which are part
    of the installed package; nothing is downloaded.
    """
    weights = weights_enum.DEFAULT
    meta = weights.meta
    details: dict[str, Any] = {}
    sizes = {}
    if meta.get("categories"):
        sizes["classes"] = len(meta["categories"])
    if meta.get("keypoint_names"):
        sizes["keypoints"] = len(meta["keypoint_names"])
    if sizes:
        details["output_size"] = sizes
    if meta.get("min_size"):
        details["min_input_size"] = _size(meta["min_size"])
    transforms = weights.transforms()
    size = getattr(transforms, "crop_size", None) or getattr(
        transforms, "resize_size", None
    )
    if size:
        details["input_size"] = _size(size)
    return details
