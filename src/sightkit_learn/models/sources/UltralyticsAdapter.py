"""Ultralytics source adapter.

architecture.id  â€” model filename (e.g. 'yolo11n-seg.pt', 'yolo11n.pt')
weights          â€” not used; ultralytics bundles weights with the model file

Task strings returned by model.task and their CVTask mapping:
  detect   â†’ CVTask.DETECTION
  segment  â†’ CVTask.SEG_INSTANCE
  classify â†’ CVTask.CLASSIFICATION
  pose     â†’ CVTask.POSE
"""

from __future__ import annotations

from typing import Any
from pathlib import Path

from omegaconf import DictConfig
from torch import nn

from sightkit_learn.models.ModelProperties import ModelProperties
from sightkit_learn.models.sources.SourceAdapter import SourceAdapter
from sightkit_learn.tasks import CVTask
from sightkit_learn.utils import get_logger

SOURCE_KEY = "ultralytics"
log = get_logger(__name__)

_TASK_TO_OUTPUTS: dict[str, list[CVTask]] = {
    "detect": [CVTask.DETECTION],
    "segment": [CVTask.SEG_INSTANCE],
    "classify": [CVTask.CLASSIFICATION],
    "pose": [CVTask.POSE],
    "semantic": [CVTask.SEG_SEMANTIC],
}


# Image size that Ultralytics trains classifiers at; other tasks use its imgsz.
_CLASSIFY_IMAGE_SIZE = 224
# Size of the published OBB weights, from https://docs.ultralytics.com/tasks/obb.
_OBB_IMAGE_SIZE = 1024

# Ultralytics' API reference for check_imgsz, which states that an image size
# must be a multiple of the model stride.
_STRIDE_DOCS = "https://docs.ultralytics.com/reference/utils/checks/"

# Ultralytics constructors that inspection can describe.
_CONSTRUCTORS = ("YOLO", "YOLOWorld", "YOLOE", "SAM", "FastSAM", "NAS", "RTDETR")


def _architecture_task(
    model_id: str, class_name: str, yaml_files: list[Path]
) -> tuple[Path | None, dict, str | None]:
    """Use this function to find a catalogue entry's architecture YAML and the task it declares.

    Parameters
    ----------
    model_id : str
        Checkpoint name or architecture YAML path.
    class_name : str
        Ultralytics constructor, used when the YAML declares no task.
    yaml_files : list[Path]
        Architecture YAMLs installed with Ultralytics.

    Returns
    -------
    tuple[Path | None, dict, str | None]
        Architecture path (or None), its parsed contents and the Ultralytics task,
        which is None when neither the YAML nor the constructor names one.
    """
    import re
    from ultralytics.nn.tasks import guess_model_task
    from ultralytics.utils import ROOT, YAML

    path = Path(model_id)
    stem = path.stem
    canonical = re.sub(r"(\d+)[nslmx](?=$|-)", r"\1", stem)
    candidates = [
        candidate for candidate in yaml_files if candidate.stem in {stem, canonical}
    ]
    if path.suffix in {".yaml", ".yml"} and path.is_file():
        architecture_path = path
    elif path.suffix in {".yaml", ".yml"} and (ROOT / path).is_file():
        architecture_path = ROOT / path
    elif len(candidates) == 1:
        architecture_path = candidates[0]
    else:
        architecture_path = None
    architecture = YAML.load(architecture_path) if architecture_path else {}
    task = guess_model_task(architecture) if architecture.get("head") else None
    if task is None:
        task = {
            "SAM": "segment",
            "FastSAM": "segment",
            "NAS": "detect",
            "RTDETR": "detect",
        }.get(class_name)
    return architecture_path, architecture, task


def _size_details(architecture: dict, task: str | None) -> dict[str, Any]:
    """Use this function to read input-size facts from Ultralytics' settings and a small build.

    The build is the bare network with random weights that are thrown away. The
    public constructors, such as ``YOLO``, are not used, because they can load
    pretrained weights.

    Parameters
    ----------
    architecture : dict
        Parsed architecture YAML. The nano scale is built when it has one; the
        stride is the same at every scale.
    task : str or None
        Ultralytics task name.

    Returns
    -------
    dict[str, Any]
        ``input_size`` and, when it can be read, ``size_divisor``. Tasks
        without a known default size give no facts.
    """
    from ultralytics.cfg import DEFAULT_CFG
    from ultralytics.nn.tasks import DetectionModel, WorldModel, YOLOEModel

    if task == "classify":
        # ClassificationTrainer's own default. ClassificationModel sets stride 1.
        return {"input_size": [_CLASSIFY_IMAGE_SIZE] * 2, "size_divisor": 1}
    if task not in {"detect", "segment", "pose", "obb"}:
        return {}
    size = _OBB_IMAGE_SIZE if task == "obb" else DEFAULT_CFG.imgsz
    details: dict[str, Any] = {"input_size": [size] * 2}
    layers = [*architecture.get("backbone", []), *architecture.get("head", [])]
    if not layers or any(layer[2] == "TorchVision" for layer in layers):
        return details  # building a TorchVision layer downloads pretrained weights
    head = layers[-1][2]
    # DetectionModel sets the stride of every box, mask, pose and RT-DETR head.
    # Text-prompted heads need the class that feeds them placeholder text.
    model_class = DetectionModel
    if head.startswith("World"):
        model_class = WorldModel
    elif head.startswith("YOLOE"):
        model_class = YOLOEModel
    scales = architecture.get("scales") or {}
    scale = "n" if "n" in scales else next(iter(scales), None)
    channels = architecture.get("ch") or architecture.get("channels") or 3
    model = model_class({**architecture, "scale": scale}, ch=channels, verbose=False)
    details["size_divisor"] = int(max(model.stride))
    if details["size_divisor"] > 32:
        # The default imgsz belongs to the P3-P5 models. The docs list P6 models
        # at other sizes, such as yolov8x-pose-p6 at 1280, so none is recorded.
        del details["input_size"]
    return details


def _documentation_links(architecture_path: Path) -> list[str]:
    """Use this function to read the documentation pages an Ultralytics architecture YAML names.

    Ultralytics writes them as header comments, such as
    ``# Model docs: https://docs.ultralytics.com/models/yolov8``. YAML parsing
    drops comments, so the file is read as text.

    Parameters
    ----------
    architecture_path : Path
        Architecture YAML installed with Ultralytics or given by path.

    Returns
    -------
    list[str]
        The model and task documentation URLs, in file order; empty when the
        file names none.
    """
    import re

    text = architecture_path.read_text(encoding="utf-8")
    return re.findall(r"^#\s*(?:Model|Task) docs:\s*(https://\S+)", text, re.MULTILINE)


def _model_class(model_id: str) -> str:
    """Use this function to select the native Ultralytics constructor for a catalogue entry."""
    name = Path(model_id).name.casefold()
    if name.startswith("fastsam"):
        return "FastSAM"
    if name.startswith(("sam", "mobile_sam")):
        return "SAM"
    if name.startswith("yolo_nas"):
        return "NAS"
    if name.startswith("rtdetr"):
        return "RTDETR"
    return "YOLO"


class UltralyticsAdapter(SourceAdapter):
    """Load native task models while preserving provider head and criterion selection."""

    discovery_filters = SourceAdapter.discovery_filters | {"kind"}
    filter_values = {
        **SourceAdapter.filter_values,
        "kind": ("architecture", "checkpoint"),
        "architecture_location": tuple(f"ultralytics.{name}" for name in _CONSTRUCTORS),
    }

    def default_location(self, model_id: str) -> str:
        """Use this function to pick the Ultralytics constructor from the model filename."""
        return f"ultralytics.{_model_class(model_id)}"

    def list_models(self, *, query=None, repository=None, cv_task=None):
        """Use this function to enumerate installed Ultralytics architectures and known pretrained checkpoints."""
        from ultralytics.utils import ROOT
        from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

        if repository:
            raise ValueError(
                "ultralytics discovery uses its installed catalogue; use query to filter model names"
            )
        identifiers = {name for name in GITHUB_ASSETS_NAMES if name.endswith(".pt")}
        yaml_files = list((ROOT / "cfg/models").rglob("*.yaml"))
        identifiers.update(path.relative_to(ROOT).as_posix() for path in yaml_files)
        for model_id in sorted(identifiers):
            if not query or query.casefold() in model_id.casefold():
                # Same task logic as inspect, so filtering never claims more.
                _, _, task = _architecture_task(
                    model_id, _model_class(model_id), yaml_files
                )
                yield {
                    "model_id": model_id,
                    "architecture_location": f"ultralytics.{_model_class(model_id)}",
                    "kind": "checkpoint"
                    if model_id.endswith(".pt")
                    else "architecture",
                    "cv_task": [
                        task.value for task in _TASK_TO_OUTPUTS.get(task or "", [])
                    ],
                }

    def fetch(self, cfg: DictConfig) -> nn.Module:
        """Load a configured model and delegate output-size adjustment to Ultralytics.

        ``output_size.classes`` sets the class count; ``output_size.keypoints``
        sets a pose model's keypoint count, keeping its values per keypoint.
        The returned model's ``args`` hold the complete Ultralytics settings that
        its native criterion reads.
        """
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg

        from sightkit_learn.models.output_size import (
            CLASSES,
            KEYPOINTS,
            output_size,
            require_supported,
        )

        sizes = output_size(cfg.architecture)
        require_supported(sizes, {CLASSES, KEYPOINTS}, SOURCE_KEY)
        log.info("loading ultralytics model %s", cfg.architecture.id)
        loaded: Any = YOLO(cfg.architecture.id, **cfg.architecture.get("kwargs", {}))
        if KEYPOINTS in sizes and loaded.task != "pose":
            raise ValueError(
                f"output_size.keypoints needs a pose model; {cfg.architecture.id!r} "
                f"is {loaded.task!r}"
            )
        loaded_model: Any = loaded.model
        # Checkpoints keep only a few args; the criterion needs the loss gains too.
        loaded_model.args = get_cfg(overrides=loaded_model.args)
        if not sizes:
            return loaded_model
        from ultralytics.nn.tasks import ClassificationModel

        if loaded.task == "classify":
            ClassificationModel.reshape_outputs(loaded_model, sizes[CLASSES])
            return loaded_model
        num_classes = sizes.get(CLASSES, loaded_model.model[-1].nc)
        rebuild: dict[str, Any] = {}
        if KEYPOINTS in sizes:
            current = tuple(loaded_model.yaml.get("kpt_shape") or (None, 3))
            if current[0] != sizes[KEYPOINTS]:
                rebuild["data_kpt_shape"] = (sizes[KEYPOINTS], current[1])
        if loaded_model.model[-1].nc != num_classes or rebuild:
            model_class = loaded.task_map[loaded.task]["model"]
            model = model_class(
                loaded_model.yaml, nc=num_classes, verbose=False, **rebuild
            )
            model.load(loaded_model, verbose=False)
            model.args = loaded_model.args
        else:
            model = loaded_model
        assert isinstance(model, nn.Module), f"expected nn.Module, got {type(model)}"
        return model

    def inspect(self, cfg: DictConfig) -> tuple[ModelProperties, dict]:
        """Use this function to describe a model from its architecture YAML without loading it."""
        import inspect
        import ultralytics
        from ultralytics.utils import ROOT
        from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

        model_id = str(cfg.architecture.id)
        location = cfg.architecture.get("location")
        class_name = (
            location.removeprefix("ultralytics.")
            if location
            else _model_class(model_id)
        )
        if class_name not in _CONSTRUCTORS:
            raise ValueError(
                f"unsupported Ultralytics constructor {location!r}; valid: "
                + ", ".join(f"ultralytics.{name}" for name in _CONSTRUCTORS)
            )
        path = Path(model_id)
        stem = path.stem
        architecture_path, architecture, task = _architecture_task(
            model_id, class_name, list((ROOT / "cfg/models").rglob("*.yaml"))
        )
        if architecture_path is None and path.name not in GITHUB_ASSETS_NAMES:
            raise ValueError(
                f"no published architecture metadata for {model_id!r}; supply an architecture YAML identifier"
            )
        # A packaged YAML is stored relative to the package, so the registry
        # holds no machine-specific path.
        architecture_file = None
        if architecture_path is not None:
            architecture_file = (
                (Path(ROOT.name) / architecture_path.relative_to(ROOT)).as_posix()
                if architecture_path.is_relative_to(ROOT)
                else str(architecture_path)
            )
        checkpoints = {stem + ".pt"}
        if path.suffix in {".yaml", ".yml"}:
            base, separator, suffix = stem.partition("-")
            checkpoints.update(
                f"{base}{scale}{separator}{suffix}.pt"
                for scale in architecture.get("scales", {})
            )
        details: dict = {}
        if architecture_path is not None and architecture:
            # Ultralytics cannot build on the meta device (its constructor runs a
            # forward pass), so most facts come from the architecture YAML; channels
            # default to the constructor's ch=3. Only the stride needs a small build.
            # The YAML's nc and kpt_shape are placeholders that Ultralytics replaces
            # with the dataset's counts, so no output size is recorded from them.
            details = {
                "in_channels": architecture.get("ch")
                or architecture.get("channels")
                or 3,
                "output_size": {},
                "read_from": ["architecture YAML"],
            }
            details = {
                key: value for key, value in details.items() if value is not None
            }
            sizes = _size_details(architecture, task)
            details.update(sizes)
            # The task docs, linked below, state the size of the OBB models.
            if "input_size" in sizes and task != "obb":
                details["read_from"].append("Ultralytics defaults")
            if "size_divisor" in sizes and task != "classify":
                details["read_from"].append("small build")
            # The pages that document this model and its task, then the page
            # that states the stride rule behind size_divisor.
            details["read_from"].extend(_documentation_links(architecture_path))
            if "size_divisor" in sizes and task != "classify":
                details["read_from"].append(_STRIDE_DOCS)
        metadata = {
            "details": details,
            "task": task,
            "nc": None,
            "names": None,
            "architecture_file": architecture_file,
            "architecture_location": f"ultralytics.{class_name}",
            "documentation": inspect.getdoc(getattr(ultralytics, class_name).__init__),
            "available_weights": sorted(checkpoints & GITHUB_ASSETS_NAMES),
        }
        return ModelProperties(cv_task=_TASK_TO_OUTPUTS.get(task or "", [])), metadata
