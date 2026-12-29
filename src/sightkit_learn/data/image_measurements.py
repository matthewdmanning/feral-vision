"""Measure a Dataset's images, to conform them to a model.

The sizes, channels, and boxes are compared with the requirements of a model, to
choose how images are fitted for training or inference. This is a step of those
workflows, not a standalone module. Pixels are not decoded.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sightkit_learn.data.acquisition import IMAGE_SUFFIXES
from sightkit_learn.data.annotations import BBoxAnnotation
from sightkit_learn.data.orientation import SIDEWAYS_ORIENTATIONS, exif_orientation


@dataclass(frozen=True)
class ImageMeasurement:
    """Sizes of one image file and of its labeled boxes.

    Parameters
    ----------
    path : Path
        Image path relative to ``images/``.
    height, width : int
        Size in pixels of the upright image, after its EXIF orientation.
    channels : int
        Channels stored in the file. A palette image counts as 3.
    boxes : numpy.ndarray
        ``(N, 4)`` float32 pixel XYXY boxes. ``N`` is 0 without boxes.
    """

    path: Path
    height: int
    width: int
    channels: int
    boxes: np.ndarray


def read_image_measurements(root: str | Path) -> list[ImageMeasurement]:
    """Measure every image under ``root/images/``.

    Only file headers are read. Boxes come from ``annotations/<image name>.txt``
    in YOLO format, or else from ``annotations/instances.json`` in COCO format.
    As in the training loader, a YOLO file is never in a subfolder of
    ``annotations/``. COCO crowd regions are left out, because one surrounds many
    objects.

    Parameters
    ----------
    root : str or Path
        Dataset root that holds ``images/`` and, optionally, ``annotations/``.

    Returns
    -------
    list[ImageMeasurement]
        One entry per image, sorted by path.

    Raises
    ------
    FileNotFoundError
        If ``images/`` is missing.
    PIL.UnidentifiedImageError
        If a file with an image suffix is not a readable image.
    ValueError
        If a box has no width or no height, or a YOLO box passes the image edge.
    """
    images = Path(root) / "images"
    annotations = Path(root) / "annotations"
    if not images.is_dir():
        raise FileNotFoundError(f"Dataset has no images/ folder: {root}")

    coco_boxes = _coco_boxes(annotations / "instances.json")
    measurements = []
    for file in images.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        path = file.relative_to(images)
        with Image.open(file) as image:
            width, height = image.size
            if exif_orientation(image) in SIDEWAYS_ORIENTATIONS:
                width, height = height, width  # as the loader and the labels see it
            channels = 3 if image.mode == "P" else len(image.getbands())
        labels = annotations / f"{path.stem}.txt"
        if labels.is_file():
            boxes = _yolo_boxes(labels, height, width)
        else:
            boxes = coco_boxes.get(path.as_posix(), np.zeros((0, 4), np.float32))
        measurements.append(ImageMeasurement(path, height, width, channels, boxes))
    return sorted(measurements, key=lambda measurement: measurement.path)


def summarize_image_measurements(
    measurements: Sequence[ImageMeasurement],
) -> dict[str, Any]:
    """Summarize image and box sizes as JSON types.

    Parameters
    ----------
    measurements : Sequence[ImageMeasurement]
        Result of :func:`read_image_measurements`.

    Returns
    -------
    dict[str, Any]
        ``images`` counts files. ``height`` and ``width`` hold the minimum,
        median, and maximum in pixels. ``channels`` maps each channel count to
        its number of images. ``images_with_boxes`` counts images. The other
        keys cover only those images: ``boxes_per_image`` holds the minimum,
        median, and maximum, ``box_short_side`` is the median in pixels, and
        ``box_coverage`` is the median share of the image inside any box. A
        value is ``None`` when there is nothing to measure.
    """
    boxed = [measurement for measurement in measurements if len(measurement.boxes)]
    short_sides = [
        side
        for measurement in boxed
        for side in (measurement.boxes[:, 2:] - measurement.boxes[:, :2])
        .min(axis=1)
        .tolist()
    ]
    channels = Counter(measurement.channels for measurement in measurements)
    return {
        "images": len(measurements),
        "height": _spread([measurement.height for measurement in measurements]),
        "width": _spread([measurement.width for measurement in measurements]),
        "channels": {str(count): channels[count] for count in sorted(channels)},
        "images_with_boxes": len(boxed),
        "boxes_per_image": _spread([len(measurement.boxes) for measurement in boxed]),
        "box_short_side": float(np.median(short_sides)) if boxed else None,
        "box_coverage": (
            float(np.median([_box_coverage(measurement) for measurement in boxed]))
            if boxed
            else None
        ),
    }


def _yolo_boxes(path: Path, height: int, width: int) -> np.ndarray:
    """Read normalized YOLO boxes as pixel XYXY boxes."""
    boxes = BBoxAnnotation(path=path).load().boxes
    assert boxes is not None
    centers, sizes = boxes[:, :2], boxes[:, 2:]
    corners = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)
    return (corners * [width, height, width, height]).astype(np.float32)


def _coco_boxes(path: Path) -> dict[str, np.ndarray]:
    """Read COCO boxes as pixel XYXY boxes, grouped by image file name."""
    if not path.is_file():
        return {}
    coco = json.loads(path.read_text(encoding="utf-8"))
    names = {image["id"]: image["file_name"] for image in coco["images"]}
    rows: dict[str, list[list[float]]] = {}
    for annotation in coco["annotations"]:
        if "bbox" in annotation and not annotation.get("iscrowd", 0):
            left, top, width, height = annotation["bbox"]
            if not (width > 0 and height > 0):
                raise ValueError(
                    f"box has no width or height in {path}, image"
                    f" {names[annotation['image_id']]!r}: {annotation['bbox']}"
                )
            rows.setdefault(names[annotation["image_id"]], []).append(
                [left, top, left + width, top + height]
            )
    return {name: np.array(boxes, dtype=np.float32) for name, boxes in rows.items()}


def _spread(values: Sequence[int]) -> dict[str, float] | None:
    """Return the minimum, median, and maximum, or None without values."""
    if not values:
        return None
    return {
        "min": min(values),
        "median": float(np.median(values)),
        "max": max(values),
    }


def _box_coverage(measurement: ImageMeasurement) -> float:
    """Return the share of an image inside any box, counting overlaps once."""
    limits = [measurement.width, measurement.height] * 2
    boxes = np.clip(measurement.boxes.astype(np.float64), 0, limits)
    xs, ys = np.unique(boxes[:, [0, 2]]), np.unique(boxes[:, [1, 3]])
    covered = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for left, top, right, bottom in boxes:
        rows = slice(np.searchsorted(ys, top), np.searchsorted(ys, bottom))
        columns = slice(np.searchsorted(xs, left), np.searchsorted(xs, right))
        covered[rows, columns] = True
    area = (np.diff(ys)[:, None] * np.diff(xs)[None] * covered).sum()
    return float(area / (measurement.width * measurement.height))
