"""Requirements that a composed recipe must meet before it reads a Dataset."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from omegaconf import OmegaConf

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
# File names of the formats that TorchVision's decode_image documents: JPEG, PNG,
# GIF, and WebP.
READABLE_IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".gif", ".webp"}
)
# Formats outside that list. data.image_conversion converts the first group. Users
# convert HEIC themselves.
CONVERTIBLE_IMAGE_SUFFIXES = frozenset({".bmp", ".tif", ".tiff", ".avif"})
HEIC_SUFFIXES = frozenset({".heic", ".heif", ".hif"})  # cameras write .hif
# Label files that a preflight reads. A Dataset has thousands, so it samples them.
BOX_FILE_SAMPLE = 20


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


def crops_classification(cfg: Any) -> bool:
    """Tell whether the recipe trains a classifier on one crop for each box."""
    return (
        TRAINING_TASKS.get(cfg.train.task) == "classification"
        and ImageFit(cfg.data.fit) is ImageFit.crop_to_box
    )


def image_normalization(cfg: Any) -> tuple[list[float], list[float]] | None:
    """Return the mean and standard deviation that the model's images need.

    The model config declares them as ``model.details.image_mean`` and
    ``image_std``, for pixels from 0 to 1.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``model``.

    Returns
    -------
    tuple[list[float], list[float]] or None
        One mean and one standard deviation for each channel, or ``None`` when the
        model config states neither.

    Raises
    ------
    ValueError
        If only one of them is set, a count differs from
        ``model.details.in_channels``, or a standard deviation is not positive.
    """
    details = getattr(cfg.model, "details", None)
    if details is None:
        return None
    mean, std = details.image_mean, details.image_std
    if mean is None and std is None:
        return None
    if mean is None or std is None:
        raise ValueError(
            "set both model.details.image_mean and model.details.image_std, or neither"
        )
    if not len(mean) == len(std) == details.in_channels:
        raise ValueError(
            f"model.details.image_mean has {len(mean)} values and image_std has"
            f" {len(std)}, but in_channels is {details.in_channels}"
        )
    if min(std) <= 0:
        raise ValueError(f"model.details.image_std must be positive, not {list(std)}")
    return list(mean), list(std)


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
    if task == "detection" or crops_classification(cfg):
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
    """Compare a recipe's task, class count, and images with its model.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``model``, ``train``, and ``data``.

    Returns
    -------
    list[Finding]
        One finding each for the task, the class count, and the image size, and
        one for the normalization when the built-in loader applies it.
    """
    findings = [_check_task(cfg), _check_model_classes(cfg), _check_image_size(cfg)]
    if cfg.train.dataloader is None and crops_classification(cfg):
        findings.append(_check_image_normalization(cfg))
    return findings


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
        adapter = get_adapter(architecture.source)
    except KeyError:
        return Finding(
            name,
            "FAIL",
            f"model.architecture.source {architecture.source!r} is unknown",
        )
    try:
        properties, _ = adapter.inspect(cfg.model)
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
    if expected < 1:
        return Finding(
            name, "FAIL", f"train.num_classes must be positive, not {expected}"
        )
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
        # Transformers calls the class count num_labels.
        key = "num_labels" if architecture.source == "hf_hub" else "num_classes"
        classes = architecture.kwargs.get(key)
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


def _check_image_normalization(cfg: Any) -> Finding:
    """Check the mean and standard deviation that the built-in loader applies."""
    name = "image_normalization"
    try:
        normalization = image_normalization(cfg)
    except ValueError as exc:
        return Finding(name, "FAIL", str(exc))
    if normalization is not None:
        mean, std = normalization
        return Finding(name, "PASS", f"images get mean {mean} and std {std}")
    if cfg.model.architecture.source in ("hf_hub", "torch_hub"):
        return Finding(
            name,
            "WARN",
            "model.details has no image_mean and image_std, so images stay from 0 to"
            " 1; pretrained weights from this source usually need both",
        )
    return Finding(name, "PASS", "the model config states no normalization")


def check_image_files(cfg: Any, files: Iterable[str]) -> Finding:
    """Check that the built-in loader can read every image of a Dataset.

    Only file names are read.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    files : Iterable[str]
        Dataset files as paths below its root, such as ``images/a.jpg``.

    Returns
    -------
    Finding
        ``FAIL`` when no file is directly in ``images/``, or one is not a JPEG,
        PNG, GIF, or WebP file by its name. ``WARN`` when the loader ignores images in
        subfolders, or ``train.dataloader`` reads the images.
    """
    name = "image_files"
    if cfg.train.dataloader is not None:
        return Finding(name, "WARN", "train.dataloader reads the images; not checked")
    folder = PurePosixPath("images")
    paths = sorted(p for p in map(PurePosixPath, files) if folder in p.parents)
    images = [path for path in paths if path.parent == folder]
    if not images:
        return Finding(
            name, "FAIL", "the built-in loader reads only files directly in images/"
        )
    unreadable = [p for p in images if p.suffix.lower() not in READABLE_IMAGE_SUFFIXES]
    if unreadable:
        steps = []
        suffixes = {path.suffix.lower() for path in unreadable}
        if suffixes & HEIC_SUFFIXES:
            steps.append("Convert HEIC images with a tool of your choice.")
        if suffixes & CONVERTIBLE_IMAGE_SUFFIXES:
            steps.append(
                "Convert BMP, TIFF, and AVIF images:"
                " python scripts/convert_images.py --config-name conversion/png"
                " conversion.source=<workspace> conversion.destination=<new workspace>."
            )
        others = sorted(suffixes - HEIC_SUFFIXES - CONVERTIBLE_IMAGE_SUFFIXES)
        if others:
            kinds = ", ".join(suffix or "no suffix" for suffix in others)
            steps.append(
                f"Save images as JPEG, PNG, GIF, or WebP, and move other files out"
                f" of images/ ({kinds})."
            )
        steps.append("Then publish the corrected Dataset.")
        return Finding(
            name,
            "FAIL",
            f"the built-in loader cannot read {len(unreadable)} of {len(images)} files"
            f" in images/, such as {unreadable[0].name}. {' '.join(steps)}",
        )
    ignored = [path for path in paths if path.parent != folder]
    if ignored:
        return Finding(
            name,
            "WARN",
            f"the built-in loader ignores {len(ignored)} files in subfolders, such as"
            f" {ignored[0]}, and reads {len(images)} images",
        )
    return Finding(name, "PASS", f"all {len(images)} images are in images/")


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
        ``FAIL`` when an image has no annotation to train on. ``WARN`` when ``train.dataloader`` reads the
        annotations, or the task has no rule in :func:`used_annotation_types`.
    """
    name = "annotation_type"
    if cfg.train.dataloader is not None:
        return Finding(
            name, "WARN", "train.dataloader reads the annotations; not checked"
        )
    paths = [PurePosixPath(file) for file in files]
    images = sorted(path for path in paths if path.parent == PurePosixPath("images"))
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


def sample_box_files(cfg: Any, files: Iterable[str]) -> list[str]:
    """Choose the label files that :func:`check_box_files` reads.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train`` and ``data``.
    files : Iterable[str]
        Dataset files as paths below its root.

    Returns
    -------
    list[str]
        At most ``BOX_FILE_SAMPLE`` box files, evenly spaced in name order. Empty
        when the built-in loader does not train on boxes.
    """
    used = used_annotation_types(cfg)
    if (
        cfg.train.dataloader is not None
        or used is None
        or used[0] is not BBoxAnnotation
    ):
        return []
    paths = [PurePosixPath(file) for file in files]
    images = {path.stem for path in paths if path.parent == PurePosixPath("images")}
    labels = sorted(
        str(path)
        for path in paths
        if path.parent == PurePosixPath("annotations")
        and ANNOTATION_TYPES.get(path.suffix.lower()) is BBoxAnnotation
        and path.stem in images
    )
    step = max(1, -(-len(labels) // BOX_FILE_SAMPLE))
    return labels[::step]


def check_box_files(cfg: Any, paths: Iterable[Path]) -> Finding:
    """Check the boxes and class ids in YOLO label files.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    paths : Iterable[Path]
        Local copies of the files from :func:`sample_box_files`.

    Returns
    -------
    Finding
        ``FAIL`` when a row is not a box, such as a polygon, when a box is not
        valid, or when a class id is not below ``train.num_classes``. ``WARN``
        when no file has a box.
    """
    name, classes, paths, boxes = "box_files", cfg.train.num_classes, list(paths), 0
    for path in paths:
        rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
        # A row is a class id and four box values. Predictions can add a score.
        wrong = [len(row) for row in rows if len(row) not in (5, 6)]
        if wrong:
            return Finding(
                name,
                "FAIL",
                f"{path.name} has a row of {wrong[0]} values; a box row has 5: class,"
                " center x, center y, width, height. Polygons need conversion",
            )
        try:
            ids = BBoxAnnotation(path).load().class_ids
        except ValueError as exc:
            return Finding(name, "FAIL", str(exc).replace(str(path), path.name))
        assert ids is not None
        outside = ids[(ids < 0) | (ids >= classes)]
        if outside.size:
            return Finding(
                name,
                "FAIL",
                f"{path.name} has class id {outside[0]}; train.num_classes {classes}"
                f" allows 0 to {classes - 1}",
            )
        boxes += len(ids)
    return Finding(
        name,
        "PASS" if boxes else "WARN",
        f"{len(paths)} sampled label files have {boxes} boxes",
    )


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
        ``FAIL`` when the counts differ, or ``names.yaml`` does not name ids from 0
        without gaps, as Ultralytics also requires. ``WARN`` when the Dataset does
        not name its classes.
    """
    name, expected = "dataset_classes", cfg.train.num_classes
    classes, origin = None, "annotations/names.yaml"
    dataset = OmegaConf.select(cfg, "train.dataloader.dataset")
    if names is not None:
        try:
            content = yaml.safe_load(names)
        except yaml.YAMLError as exc:
            return Finding(name, "FAIL", f"{origin} is not valid YAML: {exc}")
        listed = content.get("names") if isinstance(content, dict) else None
        if listed is not None and not isinstance(listed, (list, dict)):
            return Finding(name, "FAIL", f"names in {origin} is not a list or mapping")
        classes = None if listed is None else len(listed)
        if isinstance(listed, dict) and {str(key) for key in listed} != {
            str(index) for index in range(len(listed))
        }:
            return Finding(
                name,
                "FAIL",
                f"{origin} names class ids {', '.join(map(str, listed))}; ids must"
                f" run from 0 to {len(listed) - 1}",
            )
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
