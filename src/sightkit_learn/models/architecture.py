"""Architecture facts read from a model built on PyTorch's meta device.

A meta-device build creates every layer but no weight data, so it costs
milliseconds and a few megabytes, yet it still runs the model's constructor
code. Only build models from installed libraries or this repository's own code,
never from code downloaded at inspection time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn


def meta_build(builder: Callable[[], nn.Module]) -> nn.Module:
    """Use this function to construct a model on the meta device, with layers but no weight data."""
    import torch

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
