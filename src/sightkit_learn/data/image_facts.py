"""Read the image facts needed to conform a Dataset to a model.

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


@dataclass(frozen=True)
class ImageRecord:
    """Facts about one image file.

    Parameters
    ----------
    path : Path
        Image path relative to ``images/``.
    height, width : int
        Stored size in pixels.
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


def read_image_records(root: str | Path) -> list[ImageRecord]:
    """Read the facts of every image under ``root/images/``.

    Only file headers are read. Boxes come from the YOLO file with the image's
    relative path in ``annotations/``, or else from
    ``annotations/instances.json`` in COCO format. COCO crowd regions are left
    out, because one surrounds many objects.

    Parameters
    ----------
    root : str or Path
        Dataset root that holds ``images/`` and, optionally, ``annotations/``.

    Returns
    -------
    list[ImageRecord]
        One record per image, sorted by path.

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
    records = []
    for file in images.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        path = file.relative_to(images)
        with Image.open(file) as image:
            width, height = image.size
            channels = 3 if image.mode == "P" else len(image.getbands())
        labels = annotations / path.with_suffix(".txt")
        if labels.is_file():
            boxes = _yolo_boxes(labels, height, width)
        else:
            boxes = coco_boxes.get(path.as_posix(), np.zeros((0, 4), np.float32))
        records.append(ImageRecord(path, height, width, channels, boxes))
    return sorted(records, key=lambda record: record.path)


def summarize_image_records(records: Sequence[ImageRecord]) -> dict[str, Any]:
    """Summarize image and box sizes as JSON types.

    Parameters
    ----------
    records : Sequence[ImageRecord]
        Facts from :func:`read_image_records`.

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
    boxed = [record for record in records if len(record.boxes)]
    short_sides = [
        side
        for record in boxed
        for side in (record.boxes[:, 2:] - record.boxes[:, :2]).min(axis=1).tolist()
    ]
    channels = Counter(record.channels for record in records)
    return {
        "images": len(records),
        "height": _spread([record.height for record in records]),
        "width": _spread([record.width for record in records]),
        "channels": {str(count): channels[count] for count in sorted(channels)},
        "images_with_boxes": len(boxed),
        "boxes_per_image": _spread([len(record.boxes) for record in boxed]),
        "box_short_side": float(np.median(short_sides)) if boxed else None,
        "box_coverage": (
            float(np.median([_box_coverage(record) for record in boxed]))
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


def _box_coverage(record: ImageRecord) -> float:
    """Return the share of an image inside any box, counting overlaps once."""
    limits = [record.width, record.height] * 2
    boxes = np.clip(record.boxes.astype(np.float64), 0, limits)
    xs, ys = np.unique(boxes[:, [0, 2]]), np.unique(boxes[:, [1, 3]])
    covered = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for left, top, right, bottom in boxes:
        rows = slice(np.searchsorted(ys, top), np.searchsorted(ys, bottom))
        columns = slice(np.searchsorted(xs, left), np.searchsorted(xs, right))
        covered[rows, columns] = True
    area = (np.diff(ys)[:, None] * np.diff(xs)[None] * covered).sum()
    return float(area / (record.width * record.height))
