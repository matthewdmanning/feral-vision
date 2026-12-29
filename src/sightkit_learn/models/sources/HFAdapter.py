"""HuggingFace Hub source adapter."""

from __future__ import annotations

from pathlib import Path
import json
import math
from typing import Any

from huggingface_hub import hf_hub_download, model_info
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.models.sources.SourceAdapter import SourceAdapter
from sightkit_learn.tasks import CVTask
from sightkit_learn.utils import get_logger

SOURCE_KEY = "hf_hub"
log = get_logger(__name__)

# Hub pipeline tag to query for each project task, from huggingface.js
# packages/tasks/src/pipelines.ts. Pose estimation is a keypoint-detection
# subtask there, so keypoint-detection is the tag that Hub models carry. Both
# segmentation tasks share image-segmentation, so Hub search cannot tell them apart.
_TASK_TO_TAG: dict[CVTask, str] = {
    CVTask.CLASSIFICATION: "image-classification",
    CVTask.DETECTION: "object-detection",
    CVTask.POSE: "keypoint-detection",
    CVTask.SEG_SEMANTIC: "image-segmentation",
    CVTask.SEG_INSTANCE: "image-segmentation",
}

_TAG_TO_OUTPUTS: dict[str, list[CVTask]] = {
    "image-classification": [CVTask.CLASSIFICATION],
    "object-detection": [CVTask.DETECTION],
    "keypoint-detection": [CVTask.POSE],
    # Subtask names; kept for metadata that reports them directly.
    "pose-estimation": [CVTask.POSE],
    "semantic-segmentation": [CVTask.SEG_SEMANTIC],
    "instance-segmentation": [CVTask.SEG_INSTANCE],
    "image-segmentation": [CVTask.SEG_SEMANTIC, CVTask.SEG_INSTANCE],
}


class HFAdapter(SourceAdapter):
    """Inspect Hub metadata and load the Hydra-selected Transformers task head."""

    location_type = "url"

    def default_location(self, model_id: str) -> str:
        """Use this function to point architecture.location at the model's Hub page."""
        return f"https://huggingface.co/{model_id}"

    def list_models(self, *, query=None, repository=None, cv_task=None):
        """Use this function to discover Hugging Face repositories without downloading model weights."""
        from huggingface_hub import HfApi

        for model in HfApi().list_models(
            search=query,
            author=repository,
            pipeline_tag=_TASK_TO_TAG[CVTask(cv_task)] if cv_task else None,
            sort="downloads",
        ):
            yield {
                "model_id": model.id,
                "architecture_location": f"https://huggingface.co/{model.id}",
                "pipeline_tag": model.pipeline_tag,
                "cv_task": [
                    task.value
                    for task in _TAG_TO_OUTPUTS.get(model.pipeline_tag or "", [])
                ],
            }

    def fetch(self, cfg: DictConfig, *, task: str | None = None) -> nn.Module:
        """Load configured weights with native options and the selected task-head class.

        Parameters
        ----------
        cfg : DictConfig
            Model source, optional weight destination, and constructor options.
        task : str, optional
            Training task selected by Hydra; omitted for legacy generic loading.

        Returns
        -------
        nn.Module
            Native PyTorch module with the selected task implementation.
        """
        options = instantiate(cfg.architecture.get("kwargs", {}), _convert_="all")
        from sightkit_learn.models.output_size import (
            CLASSES,
            output_size,
            require_supported,
        )

        sizes = output_size(cfg.architecture)
        require_supported(sizes, {CLASSES}, SOURCE_KEY)
        if CLASSES in sizes:
            options["num_labels"] = sizes[CLASSES]
        weights = getattr(cfg, "weights", None)
        location = getattr(weights, "location", None) if weights else None

        if weights and location:
            dest = Path(location)
            dest.mkdir(parents=True, exist_ok=True)
            for filename in weights.id:
                if not (dest / filename).exists():
                    log.info("fetching %s from %s", filename, cfg.architecture.id)
                    hf_hub_download(
                        repo_id=cfg.architecture.id, filename=filename, local_dir=dest
                    )
            return _load_local(dest, list(weights.id), task=task, **options)

        return _load_direct(cfg.architecture.id, task=task, **options)

    def inspect(self, cfg: DictConfig) -> tuple[ModelProperties, dict]:
        """Use this function to describe a Hub model from its metadata and small config files."""
        try:
            info = model_info(cfg.architecture.id)
            tag = getattr(info, "pipeline_tag", None)
            model_cfg = dict(getattr(info, "config", None) or {})
            files = [item.rfilename for item in (getattr(info, "siblings", None) or [])]
            if "config.json" in files:
                config_path = hf_hub_download(
                    repo_id=cfg.architecture.id,
                    filename="config.json",
                    revision=info.sha,
                )
                model_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
            processor_cfg = {}
            if "preprocessor_config.json" in files:
                processor_path = hf_hub_download(
                    repo_id=cfg.architecture.id,
                    filename="preprocessor_config.json",
                    revision=info.sha,
                )
                processor_cfg = json.loads(
                    Path(processor_path).read_text(encoding="utf-8")
                )
            props = ModelProperties(
                cv_task=_TAG_TO_OUTPUTS.get(tag or "", []),
            )
            metadata = {
                "pipeline_tag": tag,
                "config": {
                    key: model_cfg[key]
                    for key in (
                        "model_type",
                        "architectures",
                        "num_labels",
                        "id2label",
                        "label2id",
                        "image_size",
                        "num_channels",
                    )
                    if key in model_cfg
                },
                "available_weights": [
                    name
                    for name in files
                    if name.endswith(
                        (".safetensors", ".bin", ".pt", ".pth", ".index.json")
                    )
                ],
            }
            metadata["details"] = _config_details(
                model_cfg, processor_cfg, getattr(info.safetensors, "total", None)
            )
            return props, metadata
        except Exception as exc:
            raise RuntimeError(
                f"could not inspect {cfg.architecture.id!r} from HF Hub metadata ({exc})"
            ) from exc


# Transformers model types whose docs state that images of another size than the
# pretrained one need interpolate_pos_encoding, which this project does not pass:
# https://huggingface.co/docs/transformers/model_doc/<type>. The Swin docs say so
# too, but its position embeddings are off by default.
_FIXED_SIZE_MODEL_TYPES = frozenset({"deit", "hiera", "ijepa", "vit"})


def _config_class_details(model_type: str, model_cfg: dict) -> dict:
    """Use this function to read the channels and fixed size from the installed Transformers config class.

    A Hub config.json leaves out fields that keep their documented default, and the
    config class fills them in. The class holds settings only: no model is built.

    Parameters
    ----------
    model_type : str
        ``model_type`` of the Hub config.json.
    model_cfg : dict
        Contents of the Hub config.json.

    Returns
    -------
    dict
        ``in_channels``, and the facts of :func:`_fixed_size_details`. Empty when
        the installed Transformers cannot read the config.
    """
    fields = {
        key: value
        for key, value in model_cfg.items()
        if key not in {"model_type", "transformers_version"}
    }
    try:
        import transformers

        config = transformers.AutoConfig.for_model(model_type, **fields)
        details = _fixed_size_details(config)
    # Hub configs can break an installed class in any way: a missing package
    # (ImportError), an unknown type, or a bad value (KeyError, ZeroDivisionError).
    # The facts that the files state stay valid.
    except Exception as exc:  # noqa: BLE001 - see above; stay with the files
        log.info("config class of %s skipped: %s", model_type, exc)
        return {}
    channels = getattr(getattr(config, "vision_config", config), "num_channels", None)
    if channels is not None:
        details["in_channels"] = channels
    return details


def _fixed_size_details(config: Any) -> dict:
    """Use this function to read the only input size that a Transformers model accepts.

    Parameters
    ----------
    config : transformers.PreTrainedConfig
        Config of the installed class, with its defaults filled in.

    Returns
    -------
    dict
        ``input_size`` and ``fixed_input_size``, or nothing when the model type is
        not documented to have a fixed size.
    """
    if config.model_type not in _FIXED_SIZE_MODEL_TYPES:
        return {}
    size = config.image_size
    return {
        "input_size": [size, size] if isinstance(size, int) else list(size),
        "fixed_input_size": True,
    }


def _processor_normalization(processor_cfg: dict) -> dict:
    """Use this function to read the mean and std that a Hub preprocessor_config.json gives 0 to 1 pixels.

    A file that turns the step off, or that does not scale 8-bit pixels to 0 to 1
    first, states values for another pixel range, so it gives no facts.
    """
    mean, std = processor_cfg.get("image_mean"), processor_cfg.get("image_std")
    scales = (
        processor_cfg.get("do_rescale", True)
        and math.isclose(
            processor_cfg.get("rescale_factor", 1 / 255), 1 / 255, rel_tol=1e-3
        )
        and not processor_cfg.get("rescale_offset")
    )
    if not (mean and std and scales and processor_cfg.get("do_normalize", True)):
        return {}
    return {"image_mean": mean, "image_std": std}


def _processor_input_size(processor_cfg: dict) -> list[int] | None:
    """Use this function to read the [height, width] that a Hub preprocessor_config.json gives the model.

    The crop is the last step, so ``crop_size`` wins over ``size``; a step that the
    file turns off is skipped. A size that only limits the longest edge, such as
    DETR's 800 to 1333 pixels, varies with each image and stays unknown.
    """
    for key, step in (("crop_size", "do_center_crop"), ("size", "do_resize")):
        value = processor_cfg.get(key)
        if value is None or processor_cfg.get(step) is False:
            continue
        if isinstance(value, int):
            # Older files write DETR's range as size plus max_size.
            ranged = key == "size" and processor_cfg.get("max_size") is not None
            return None if ranged else [value, value]
        if not isinstance(value, dict):
            return None
        if value.get("height") and value.get("width"):
            return [value["height"], value["width"]]
        if value.get("shortest_edge") and not value.get("longest_edge"):
            return [value["shortest_edge"]] * 2
        return None
    return None


def _timm_details(model_cfg: dict) -> dict:
    """Use this function to read the input size and normalization that timm states in a Hub config.json.

    timm documents ``pretrained_cfg.input_size`` as (channels, height, width) and
    ``fixed_input_size`` as whether the model accepts only one size. ``mean`` and
    ``std`` are for pixels from 0 to 1. Other
    libraries do not write ``pretrained_cfg``, and get no facts here.
    """
    pretrained = model_cfg.get("pretrained_cfg") or {}
    if "input_size" not in pretrained:
        return {}
    channels, height, width = pretrained["input_size"]
    details = {"in_channels": channels, "input_size": [height, width]}
    if "fixed_input_size" in pretrained:
        details["fixed_input_size"] = pretrained["fixed_input_size"]
    if "mean" in pretrained and "std" in pretrained:
        details["image_mean"] = list(pretrained["mean"])
        details["image_std"] = list(pretrained["std"])
    if model_cfg.get("num_classes"):
        details["output_size"] = {"classes": model_cfg["num_classes"]}
    return details


def _config_details(
    model_cfg: dict, processor_cfg: dict | None = None, num_params: int | None = None
) -> dict:
    """Use this function to read architecture facts from the files and metadata that a Hub model publishes.

    Without an ``image_size`` in the config, the input size comes from the
    preprocessor config, which also gives the normalization. A timm model states its
    input size in ``pretrained_cfg``. No model is built, and repository code is never
    loaded.

    Parameters
    ----------
    model_cfg : dict
        Contents of the Hub config.json.
    processor_cfg : dict, optional
        Contents of the Hub preprocessor_config.json.
    num_params : int, optional
        Parameter count in the Hub's safetensors metadata.

    Returns
    -------
    dict
        Facts for ``model.details``.
    """
    details: dict = {"read_from": [], **_timm_details(model_cfg)}
    labels = model_cfg.get("num_labels") or len(model_cfg.get("id2label") or {})
    if labels:
        details["output_size"] = {"classes": labels}
    for key, value in (
        ("in_channels", model_cfg.get("num_channels")),
        ("input_size", model_cfg.get("image_size")),
    ):
        if value is not None:
            details[key] = (
                [value, value]
                if key == "input_size" and isinstance(value, int)
                else value
            )
    if len(details) > 1:
        details["read_from"].append("Hub config.json")
    processor_cfg = processor_cfg or {}
    processor_facts = _processor_normalization(processor_cfg)
    size = _processor_input_size(processor_cfg)
    if size is not None:
        processor_facts["input_size"] = size
    processor_facts = {
        key: value for key, value in processor_facts.items() if key not in details
    }
    if processor_facts:
        details.update(processor_facts)
        details["read_from"].append("Hub preprocessor_config.json")
    if num_params is not None:
        details["num_params"] = num_params
        details["read_from"].append("Hub safetensors metadata")
    model_type = model_cfg.get("model_type")
    if model_type:
        details_from_class = _config_class_details(model_type, model_cfg)
        # The config class fills in what the file leaves out, and never replaces it.
        if any(key not in details for key in details_from_class):
            details["read_from"].append("Transformers config class")
        details.update(details_from_class)
    details = {key: value for key, value in details.items() if value is not None}
    return details if details["read_from"] else {}


def _auto_model(task: str | None):
    """Select the upstream Transformers task-head auto class without fetching a model."""
    import transformers
    from sightkit_learn.tasks import TRAINING_TASKS

    classes = {
        "generic": "AutoModel",
        "classification": "AutoModelForImageClassification",
        "detection": "AutoModelForObjectDetection",
        "semantic_segmentation": "AutoModelForSemanticSegmentation",
        "instance_segmentation": "AutoModelForInstanceSegmentation",
        "panoptic_segmentation": "AutoModelForUniversalSegmentation",
        "pose": "AutoModelForPoseEstimation",
    }
    return getattr(transformers, classes[TRAINING_TASKS[task or "generic"]])


def _load_local(
    dest: Path, filenames: list[str], *, task: str | None = None, **options: Any
) -> nn.Module:
    """Load an explicit serialized module or a local Transformers task model."""
    if len(filenames) == 1 and Path(filenames[0]).suffix in {".pt", ".pth"}:
        import torch

        return torch.load(dest / filenames[0], map_location="cpu", weights_only=False)
    return _auto_model(task).from_pretrained(
        str(dest), local_files_only=True, **options
    )


def _load_direct(repo_id: str, *, task: str | None = None, **options: Any) -> nn.Module:
    """Load the selected upstream task class using the configured provider options."""
    return _auto_model(task).from_pretrained(repo_id, **options)
