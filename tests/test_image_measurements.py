"""Contracts for measuring the images and boxes of a Dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageOps

from sightkit_learn.data.image_measurements import (
    read_image_measurements,
    summarize_image_measurements,
)


def _save(root: Path, name: str, size: tuple[int, int], mode: str = "RGB") -> None:
    """Write one blank image; ``size`` is (height, width)."""
    path = root / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size[::-1]).save(path)


def _label(root: Path, name: str, text: str) -> None:
    path = root / "annotations" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.mark.parametrize(
    ("mode", "channels"),
    [("L", 1), ("I;16", 1), ("P", 3), ("RGB", 3), ("RGBA", 4)],
)
def test_measurements_hold_the_stored_size_and_channels(tmp_path, mode, channels):
    _save(tmp_path, "a.png", (12, 20), mode)

    [image] = read_image_measurements(tmp_path)

    assert image.path == Path("a.png")
    assert (image.height, image.width) == (12, 20)
    assert image.channels == channels
    assert image.boxes.shape == (0, 4)
    assert image.boxes.dtype == np.float32


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_measurements_hold_the_size_of_the_upright_image(tmp_path, suffix, orientation):
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = orientation
    path = tmp_path / "images" / f"a.{suffix}"
    path.parent.mkdir()
    Image.new("RGB", (20, 12)).save(path, exif=exif)
    _label(tmp_path, "a.txt", "0 0.5 0.5 1 1\n")

    [image] = read_image_measurements(tmp_path)

    with Image.open(path) as stored:
        width, height = ImageOps.exif_transpose(stored).size
    assert (image.height, image.width) == (height, width)
    np.testing.assert_allclose(image.boxes, [[0, 0, width, height]])


@pytest.mark.parametrize("exif", [b"Exif\0\0not a TIFF header", b"xx"])
def test_damaged_exif_data_counts_as_upright(tmp_path, exif):
    path = tmp_path / "images" / "a.webp"
    path.parent.mkdir()
    Image.new("RGB", (20, 12)).save(path, exif=exif)

    [image] = read_image_measurements(tmp_path)

    assert (image.height, image.width) == (12, 20)


def test_measurements_are_sorted_and_skip_other_files(tmp_path):
    for name in ("b.png", "class_2/a.jpg", "class_1/c.webp"):
        _save(tmp_path, name, (8, 8))
    (tmp_path / "images" / "notes.csv").write_text("not an image")

    paths = [image.path.as_posix() for image in read_image_measurements(tmp_path)]

    assert paths == ["b.png", "class_1/c.webp", "class_2/a.jpg"]


def test_yolo_and_coco_boxes_give_equal_measurements(tmp_path):
    yolo, coco = tmp_path / "yolo", tmp_path / "coco"
    for root in (yolo, coco):
        _save(root, "sub/a.png", (40, 80))
        _save(root, "b.png", (30, 30))
    _label(yolo, "a.txt", "0 0.25 0.5 0.25 0.5\n1 0.75 0.5 0.25 0.5\n")
    boxes = [[10, 10, 20, 20], [50, 10, 20, 20]]
    instances = {
        "images": [
            {"id": 1, "file_name": "sub/a.png"},
            {"id": 2, "file_name": "b.png"},
        ],
        "annotations": [
            *({"image_id": 1, "bbox": box, "iscrowd": 0} for box in boxes),
            {"image_id": 2, "bbox": [0, 0, 30, 30], "iscrowd": 1},
        ],
    }
    _label(coco, "instances.json", json.dumps(instances))

    for ours, theirs in zip(
        read_image_measurements(yolo), read_image_measurements(coco), strict=True
    ):
        assert ours.path == theirs.path
        np.testing.assert_allclose(ours.boxes, theirs.boxes)
    [plain, boxed] = read_image_measurements(coco)
    assert plain.boxes.shape == (0, 4)
    np.testing.assert_allclose(boxed.boxes, [[10, 10, 30, 30], [50, 10, 70, 30]])


@pytest.mark.parametrize("size", [(0, 20), (20, 0), (0, 0)])
@pytest.mark.parametrize("label_format", ["yolo", "coco"])
def test_box_without_width_or_height_is_rejected(tmp_path, label_format, size):
    _save(tmp_path, "a.png", (40, 40))
    width, height = size
    if label_format == "yolo":
        _label(tmp_path, "a.txt", f"0 0.5 0.5 {width / 40} {height / 40}\n")
    else:
        instances = {
            "images": [{"id": 1, "file_name": "a.png"}],
            "annotations": [{"image_id": 1, "bbox": [10, 10, width, height]}],
        }
        _label(tmp_path, "instances.json", json.dumps(instances))

    with pytest.raises(ValueError, match="box"):
        read_image_measurements(tmp_path)


def test_summary_describes_sizes_channels_and_boxes(tmp_path):
    _save(tmp_path, "a.png", (40, 80))
    _save(tmp_path, "b.png", (20, 20), "L")
    _save(tmp_path, "c.png", (60, 40))
    # Two boxes that overlap by half cover 3/8 of the image, not 1/2.
    _label(tmp_path, "a.txt", "0 0.25 0.5 0.5 0.5\n0 0.5 0.5 0.5 0.5\n")

    summary = json.loads(
        json.dumps(summarize_image_measurements(read_image_measurements(tmp_path)))
    )

    assert summary == {
        "images": 3,
        "height": {"min": 20, "median": 40.0, "max": 60},
        "width": {"min": 20, "median": 40.0, "max": 80},
        "channels": {"1": 1, "3": 2},
        "images_with_boxes": 1,
        "boxes_per_image": {"min": 2, "median": 2.0, "max": 2},
        "box_short_side": 20.0,
        "box_coverage": 0.375,
    }


def test_summary_without_images_has_no_measurements(tmp_path):
    (tmp_path / "images").mkdir()

    summary = summarize_image_measurements(read_image_measurements(tmp_path))

    assert summary["images"] == 0
    assert summary["height"] is None
    assert summary["box_coverage"] is None


def test_missing_images_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no images/ folder"):
        read_image_measurements(tmp_path)
