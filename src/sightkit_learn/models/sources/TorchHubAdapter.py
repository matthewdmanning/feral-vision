"""Torch Hub source adapter.

architecture.id  â€” torch.hub repo (e.g. 'ultralytics/ultralytics')
architecture.location â€” model entrypoint passed to torch.hub.load
weights.id[0]    â€” legacy entrypoint when architecture.location is absent
"""

from __future__ import annotations

import ast
import base64
import inspect
import json
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from omegaconf import DictConfig
from torch import nn

from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.models.sources.SourceAdapter import SourceAdapter
from sightkit_learn.tasks import CVTask
from sightkit_learn.utils import get_logger

SOURCE_KEY = "torch_hub"
log = get_logger(__name__)


def _prepare_repository(repository: str):
    """Use this function to retain installed TorchVision extensions when Hub adds its source checkout to sys.path."""
    if repository.split(":", 1)[0] == "pytorch/vision":
        import torchvision

        return torchvision
    return None


def _has_keypoints(vision, entrypoint: str) -> bool:
    """Use this function to check TorchVision weight metadata for keypoint names without loading weights."""
    try:
        weights = vision.models.get_model_weights(entrypoint)
    except ValueError:
        return False
    return any(weight.meta.get("keypoint_names") for weight in weights)


def _vision_task(vision, entrypoint: str) -> CVTask | None:
    """Use this function to read an entrypoint's project task from installed TorchVision model groups.

    TorchVision groups keypoint models with detection; weights that name
    keypoints (Keypoint R-CNN) mark a pose model.
    """
    for module, task in [
        (vision.models, CVTask.CLASSIFICATION),
        (vision.models.detection, CVTask.DETECTION),
        (vision.models.segmentation, CVTask.SEG_SEMANTIC),
    ]:
        if entrypoint in vision.models.list_models(module=module):
            if entrypoint.startswith("maskrcnn"):
                return CVTask.SEG_INSTANCE
            if task is CVTask.DETECTION and _has_keypoints(vision, entrypoint):
                return CVTask.POSE
            return task
    return None


def _vision_details(vision, entrypoint: str, builder, kwargs: Any = None) -> dict:
    """Use this function to read architecture facts of an installed TorchVision model with the methods for its type.

    Weights metadata states the facts of pretrained models. A meta-device build
    adds the layers, and a detection model's own resize step gives its input size.
    A model that cannot be built that way keeps the facts from its weights.

    Parameters
    ----------
    vision : module
        Installed ``torchvision``.
    entrypoint : str
        Name of the model builder, such as ``vit_b_16``.
    builder : callable
        Builder of that name.
    kwargs : Mapping, optional
        ``architecture.kwargs`` of the model config. ``weights`` selects the
        weights to describe, or else their default entry. A model that accepts
        only one size takes it from ``weights`` or ``image_size`` here, or else
        from its constructor.

    Returns
    -------
    dict
        Facts for ``model.details``.
    """
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    from sightkit_learn.models.architecture import (
        meta_build,
        module_details,
        torchvision_detection_details,
        torchvision_fixed_size,
        torchvision_weight_details,
    )

    kwargs = kwargs or {}
    options = {"weights": None}
    if "image_size" in kwargs:
        options["image_size"] = kwargs["image_size"]
    if "weights_backbone" in inspect.signature(builder).parameters:
        options["weights_backbone"] = None
    details: dict = {}
    read_from = []
    fixed_size = False
    try:
        model = meta_build(lambda: builder(**options))
    except NotImplementedError as exc:  # RegNet initializes with real data
        log.info("meta build of %s skipped: %s", entrypoint, exc)
    else:
        details = module_details(model)
        read_from.append("meta build")
        fixed_size = torchvision_fixed_size(model)
        transform = getattr(model, "transform", None)
        if isinstance(transform, GeneralizedRCNNTransform):
            details.update(torchvision_detection_details(transform))
            read_from.append("model resize step")
    try:
        entries = vision.models.get_model_weights(entrypoint)
    except ValueError:
        return {**details, "read_from": read_from} if details else {}
    # TorchVision takes a name such as DEFAULT or ViT_B_16_Weights.DEFAULT.
    selected = kwargs.get("weights")
    name = str(selected).rpartition(".")[-1] if selected else "DEFAULT"
    weight_details = torchvision_weight_details(entries[name])
    if fixed_size:
        details["fixed_input_size"] = True
        weight_details.pop("min_input_size", None)  # input_size says it all
        if not selected:
            # Without weights, the constructor alone sets the size.
            details["input_size"] = [model.image_size] * 2
    read_from.append("weights metadata")
    built_sizes = details.pop("output_size", {})
    weight_sizes = weight_details.pop("output_size", {})
    if weight_sizes:
        # Weights name the head, so a generic last-layer size adds nothing.
        built_sizes.pop("out_features", None)
    details = {**weight_details, **details, "read_from": read_from}
    sizes = {**built_sizes, **weight_sizes}
    if sizes:
        details["output_size"] = sizes
    return details


def _hub_metadata(repository: str) -> tuple[dict, str]:
    """Use this function to read published Hub entrypoint declarations without executing repository code."""
    repo, _, ref = repository.partition(":")
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("repository must be owner/repo[:ref]")
    url = f"https://api.github.com/repos/{quote(parts[0], safe='')}/{quote(parts[1], safe='')}/contents/hubconf.py"
    if ref:
        url += "?" + urlencode({"ref": ref})
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "feral-vision-model-inspector",
        },
    )
    with urlopen(request, timeout=30) as response:
        document = json.load(response)
    source = base64.b64decode(document["content"]).decode("utf-8")
    entries = {}
    for node in ast.parse(source).body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and not node.name.startswith("_"):
            entries[node.name] = {
                "documentation": ast.get_docstring(node),
                "declaration": ast.unparse(node.args)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                else None,
            }
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if not name.startswith("_") and name != "*":
                    entries[name] = {
                        "documentation": None,
                        "source_module": node.module,
                    }
    return entries, document["html_url"]


class TorchHubAdapter(SourceAdapter):
    """Load the configured Hub entrypoint with Hydra-selected native options."""

    location_type = "hub_entrypoint"

    def list_models(self, *, query=None, repository=None, cv_task=None):
        """Use this function to discover entrypoints in an explicitly supplied Torch Hub repository."""
        if not repository:
            raise ValueError(
                "torch_hub discovery requires repository='owner/repo[:ref]'; Hub has no global repository catalogue"
            )
        entries, _ = _hub_metadata(repository)
        # Only pytorch/vision has an installed source of task information.
        vision = _prepare_repository(repository)
        for name in sorted(entries):
            if not query or query.casefold() in name.casefold():
                task = _vision_task(vision, name) if vision is not None else None
                yield {
                    "model_id": repository,
                    "architecture_location": name,
                    "cv_task": [task.value] if task else [],
                }

    def fetch(self, cfg: DictConfig) -> nn.Module:
        """Delegate configured model construction to the upstream Hub implementation."""
        import torch

        from sightkit_learn.models.output_size import output_size, require_supported

        # Hub entrypoints take their own sizing arguments (for TorchVision,
        # num_classes or num_keypoints) through architecture.kwargs.
        require_supported(output_size(cfg.architecture), set(), SOURCE_KEY)
        weights = getattr(cfg, "weights", None)
        _prepare_repository(cfg.architecture.id)
        model_name = cfg.architecture.get("location")
        if not model_name:
            model_name = weights.id[0] if weights and weights.id else "default"
        log.info("loading %s from torch.hub repo %s", model_name, cfg.architecture.id)
        from hydra.utils import instantiate

        options = {
            "verbose": False,
            "trust_repo": True,
            **instantiate(cfg.architecture.get("kwargs", {}), _convert_="all"),
        }
        return torch.hub.load(cfg.architecture.id, model_name, **options)

    def inspect(self, cfg: DictConfig) -> tuple[ModelProperties, dict]:
        """Use this function to describe a Hub entrypoint without running repository code."""
        entrypoint = cfg.architecture.get("location")
        weights = cfg.get("weights")
        if not entrypoint:
            entrypoint = weights.id[0] if weights and weights.id else "default"
        entries, source_url = _hub_metadata(cfg.architecture.id)
        if entrypoint not in entries:
            raise ValueError(
                f"no published Hub entrypoint {entrypoint!r} in {cfg.architecture.id!r}"
            )
        properties = ModelProperties()
        metadata = {
            **entries[entrypoint],
            "entrypoint": entrypoint,
            "source_url": source_url,
            "available_weights": None,
            "nc": None,
            "names": None,
        }
        vision = _prepare_repository(cfg.architecture.id)
        if vision is not None:
            if entrypoint not in vision.models.list_models():
                return properties, metadata
            builder = vision.models.get_model_builder(entrypoint)
            metadata["documentation_version"] = vision.__version__
            metadata["documentation"] = inspect.getdoc(builder)
            metadata["declaration"] = str(inspect.signature(builder))
            task = _vision_task(vision, entrypoint)
            if task is not None:
                properties.cv_task = [task]
            try:
                variants = vision.models.get_model_weights(entrypoint)
            except ValueError:
                # Hub also exports helper entrypoints that have no weight enum.
                variants = []
            metadata["available_weights"] = [
                {"id": weight.name, "location": weight.url} for weight in variants
            ]
            for weight in variants:
                categories = weight.meta.get("categories")
                if categories:
                    metadata["nc"] = len(categories)
                    metadata["names"] = dict(enumerate(categories))
                    break
            metadata["details"] = _vision_details(
                vision, entrypoint, builder, cfg.architecture.get("kwargs")
            )
        return properties, metadata
