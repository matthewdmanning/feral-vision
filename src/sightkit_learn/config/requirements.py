"""Requirements that a composed recipe must meet before it reads a Dataset."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from omegaconf import DictConfig, OmegaConf

from sightkit_learn.config.schema import ImageFit
from sightkit_learn.data.annotations import (
    ANNOTATION_TYPES,
    Annotation,
    BBoxAnnotation,
    MaskAnnotation,
    group_annotation_files,
)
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


@dataclass(frozen=True)
class Finding:
    """Result of comparing one part of a recipe, its Dataset, and its model.

    Parameters
    ----------
    name : str
        Short name of the check.
    status : {"PASS", "WARN", "FAIL"}
        ``FAIL`` means that they do not fit. ``WARN`` means that nothing states
        the fact to compare, or that the difference can be deliberate.
    detail : str
        What was compared.
    """

    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    detail: str


def check_recipe_model(cfg: Any) -> list[Finding]:
    """Compare a recipe's task, class count, and image size with its model.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``model``, ``train``, and ``data``.

    Returns
    -------
    list[Finding]
        One finding for each of the three checks.
    """
    return [_check_task(cfg), _check_model_classes(cfg), _check_image_size(cfg)]


def _check_task(cfg: Any) -> Finding:
    """Compare ``train.task`` with the task that the model's source states."""
    from sightkit_learn.models.register_model import get_adapter

    name, task = "model_task", TRAINING_TASKS.get(cfg.train.task)
    if task is None:
        return Finding(name, "FAIL", f"train.task {cfg.train.task!r} is unknown")
    if task == "generic":
        return Finding(name, "WARN", "train.task is generic, which names no task")

    architecture, weights = cfg.model.architecture, cfg.model.weights
    if architecture.source == "hf_hub" and not (weights and weights.location):
        return Finding(name, "PASS", f"Transformers builds the head for {task}")
    unknown = f"the source of {architecture.id!r} states no task to compare with {task}"
    if architecture.source in ("local", "hf_hub"):
        return Finding(name, "WARN", unknown)
    try:
        properties, _ = get_adapter(architecture.source).inspect(cfg.model)
    except ValueError as exc:  # a custom checkpoint has no published metadata
        return Finding(name, "WARN", f"{unknown}: {exc}")
    if not properties.cv_task:
        return Finding(name, "WARN", unknown)
    tasks = [TRAINING_TASKS[model_task.value] for model_task in properties.cv_task]
    return Finding(
        name,
        "PASS" if task in tasks else "FAIL",
        f"train.task is {task}; {architecture.id!r} is a model for {', '.join(tasks)}",
    )


def _check_model_classes(cfg: Any) -> Finding:
    """Compare ``train.num_classes`` with the model head and the class weights."""
    from sightkit_learn.models.output_size import CLASSES, output_size

    name, expected = "model_classes", cfg.train.num_classes
    if TRAINING_TASKS.get(cfg.train.task) == "generic":
        return Finding(name, "WARN", "train.task is generic, which needs no classes")
    weights = cfg.data.class_similarity
    if weights and len(weights) != expected:
        return Finding(
            name,
            "FAIL",
            f"train.num_classes is {expected}; data.class_similarity has"
            f" {len(weights)} values",
        )

    architecture, details = cfg.model.architecture, cfg.model.details
    try:
        classes = output_size(architecture).get(CLASSES)
    except ValueError as exc:
        return Finding(name, "FAIL", str(exc))
    if classes is None:
        classes = architecture.kwargs.get("num_classes")
    if classes is None and details is not None:
        classes = details.output_size.get(CLASSES)
    if classes is None:
        return Finding(
            name,
            "WARN",
            "the model config states no class count to compare with"
            f" train.num_classes {expected}; set model.architecture.output_size.classes",
        )
    detail = f"train.num_classes is {expected}; the model has {classes} classes"
    if classes == expected:
        return Finding(name, "PASS", detail)
    if architecture.source == "torch_hub":
        # TorchVision counts the background as a class for some tasks.
        return Finding(name, "WARN", f"{detail}, which can include the background")
    return Finding(name, "FAIL", detail)


def _check_image_size(cfg: Any) -> Finding:
    """Compare ``data.image_size`` with the size facts in ``model.details``."""
    from sightkit_learn.models.architecture import check_image_size

    name, size, details = "image_size", cfg.data.image_size, cfg.model.details
    loader = cfg.train.dataloader
    if loader is not None and "data.image_size" not in OmegaConf.to_yaml(loader):
        return Finding(
            name, "WARN", "train.dataloader does not use data.image_size; not checked"
        )
    try:
        check_image_size(details, size)
    except ValueError as exc:
        return Finding(name, "FAIL", str(exc))
    expected = details.input_size if details is not None else None
    if expected is None:
        return Finding(
            name, "WARN", f"model.details has no input_size to compare with {size}"
        )
    same = all(side == size for side in expected)
    return Finding(
        name,
        "PASS" if same else "WARN",
        f"data.image_size is {size}; the model expects {list(expected)} (height, width)",
    )


def check_annotation_type(cfg: Any, files: Iterable[str]) -> Finding:
    """Check that every image has an annotation of the type that its task needs.

    Only file names are read. A box file can be empty, because an image can hold
    no object.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train`` and ``data``.
    files : Iterable[str]
        Dataset files as paths below its root, such as ``images/a.jpg``.

    Returns
    -------
    Finding
        ``FAIL`` when the built-in loader has no image to read, or an image has
        no annotation to train on. ``WARN`` when ``train.dataloader`` reads the
        annotations, or the task has no rule in :func:`used_annotation_types`.
    """
    name = "annotation_type"
    if cfg.train.dataloader is not None:
        return Finding(
            name, "WARN", "train.dataloader reads the annotations; not checked"
        )
    paths = [PurePosixPath(file) for file in files]
    images = sorted(path for path in paths if path.parent == PurePosixPath("images"))
    if not images:
        return Finding(
            name, "FAIL", "the built-in loader reads only files directly in images/"
        )

    used = used_annotation_types(cfg)
    # The first type is the training target. A second one only chooses the crop.
    wanted = tuple(ANNOTATION_TYPES.values()) if used is None else used[:1]
    annotated = group_annotation_files(
        path
        for path in paths
        if path.parent == PurePosixPath("annotations")
        and ANNOTATION_TYPES.get(path.suffix.lower()) in wanted
    )
    kinds = " or ".join(sorted({kind.__name__ for kind in wanted}))
    missing = [path.name for path in images if path.stem not in annotated]
    if missing:
        return Finding(
            name,
            "FAIL",
            f"{len(missing)} of {len(images)} images have no {kinds} file for"
            f" {cfg.train.task}, such as {missing[0]}",
        )
    if used is None:
        return Finding(
            name,
            "WARN",
            f"the built-in loader has no annotation rule for {cfg.train.task};"
            f" every image has a {kinds} file",
        )
    return Finding(name, "PASS", f"all {len(images)} images have a {kinds} file")


def check_dataset_classes(
    cfg: Any, files: Iterable[str], names: str | None = None
) -> Finding:
    """Compare ``train.num_classes`` with the classes that a Dataset names.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train`` and ``data``.
    files : Iterable[str]
        Dataset files as paths below its root.
    names : str, optional
        Text of ``annotations/names.yaml``. Without it, class folders are counted
        when ``train.dataloader`` reads ``images/`` with TorchVision's
        ``ImageFolder``.

    Returns
    -------
    Finding
        ``WARN`` when the Dataset does not name its classes.
    """
    name, expected = "dataset_classes", cfg.train.num_classes
    classes, origin = None, "annotations/names.yaml"
    dataset = OmegaConf.select(cfg, "train.dataloader.dataset")
    if names is not None:
        content = OmegaConf.create(names)
        listed = content.get("names") if isinstance(content, DictConfig) else None
        classes = None if listed is None else len(listed)
    elif (
        OmegaConf.is_dict(dataset)
        and dataset.get("_target_") == "torchvision.datasets.ImageFolder"
        and dataset.get("root") == f"{cfg.data.root}/images"
    ):
        origin = "images/"
        parts = [PurePosixPath(file).parts for file in files]
        classes = len({p[1] for p in parts if p[0] == "images" and len(p) > 2})
    if classes is None:
        return Finding(
            name,
            "WARN",
            "the Dataset does not name its classes; train.num_classes"
            f" {expected} is not checked",
        )
    return Finding(
        name,
        "PASS" if classes == expected else "FAIL",
        f"train.num_classes is {expected}; {origin} has {classes} classes",
    )
