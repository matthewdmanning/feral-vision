"""Verify that a correction is derived from model.details alone and fixes the images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sightkit_learn.data.augmentations import materialize_detection_variant
from sightkit_learn.data.image_measurements import read_image_measurements
from sightkit_learn.data.variant_correction import derive_correction, find_mismatches

SEED = 7
LABEL = "0 0.5 0.5 0.4 0.4\n"


def _dataset(root: Path, sizes: list[tuple[int, int]], channels: int = 3) -> Path:
    """Write a seeded YOLO Dataset with one box per image."""
    rng = np.random.default_rng(SEED)
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    for index, (height, width) in enumerate(sizes):
        shape = (height, width) if channels == 1 else (height, width, channels)
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        cv2.imwrite(str(root / "images" / f"{index}.png"), image)
        (root / "annotations" / f"{index}.txt").write_text(LABEL)
    return root


def _apply(source: Path, correction: dict, destination: Path) -> Path:
    return materialize_detection_variant(
        source, destination, correction["ops"], seed=correction["seed"]
    )


def test_fitting_dataset_needs_no_correction(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(64, 64)])
    measurements = read_image_measurements(root)

    assert (
        derive_correction(
            {"size_divisor": 32, "in_channels": 3}, measurements, name="fix", seed=SEED
        )
        is None
    )


def test_unset_facts_are_not_corrected(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(50, 70)])

    assert (
        derive_correction({}, read_image_measurements(root), name="fix", seed=SEED)
        is None
    )


def test_size_divisor_correction_is_read_from_the_model(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(50, 70), (64, 96)])
    measurements = read_image_measurements(root)

    for divisor in (16, 32):
        correction = derive_correction(
            {"size_divisor": divisor}, measurements, name="fix", seed=SEED
        )
        variant = _apply(root, correction, tmp_path / f"variant{divisor}")
        sizes = {(m.height, m.width) for m in read_image_measurements(variant)}
        assert all(h % divisor == 0 and w % divisor == 0 for h, w in sizes)
        assert correction["ops"][0]["pad_height_divisor"] == divisor


def test_fixed_input_size_keeps_boxes_valid(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(100, 200)])
    details = {"input_size": [64, 96], "fixed_input_size": True}
    correction = derive_correction(
        details, read_image_measurements(root), name="fix", seed=SEED
    )

    variant = _apply(root, correction, tmp_path / "variant")

    measured = read_image_measurements(variant)
    assert [(m.height, m.width) for m in measured] == [(64, 96)]
    assert find_mismatches(details, measured) == []
    assert len(measured[0].boxes) == 1


def test_min_input_size_is_reached_by_padding(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(20, 30)])
    details = {"min_input_size": [32, 48]}
    correction = derive_correction(
        details, read_image_measurements(root), name="fix", seed=SEED
    )

    variant = _apply(root, correction, tmp_path / "variant")

    assert find_mismatches(details, read_image_measurements(variant)) == []


def test_gray_images_are_converted_to_the_model_channels(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(32, 32)], channels=1)
    # The detection variant reader decodes every image as color, so check the rule
    # on the measured files and the operation that the correction defines.
    correction = derive_correction(
        {"in_channels": 3}, read_image_measurements(root), name="fix", seed=SEED
    )

    assert correction["ops"] == [{"name": "ToRGB", "num_output_channels": 3, "p": 1.0}]
    variant = _apply(root, correction, tmp_path / "variant")
    assert {m.channels for m in read_image_measurements(variant)} == {3}


def test_rgb_images_are_converted_to_one_channel(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(32, 32)])
    details = {"in_channels": 1}
    correction = derive_correction(
        details, read_image_measurements(root), name="fix", seed=SEED
    )

    variant = _apply(root, correction, tmp_path / "variant")

    assert find_mismatches(details, read_image_measurements(variant)) == []


def test_only_enabled_kinds_are_corrected(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(50, 70)])
    measurements = read_image_measurements(root)

    assert (
        derive_correction(
            {"size_divisor": 32},
            measurements,
            name="fix",
            seed=SEED,
            kinds=["channels"],
        )
        is None
    )
    with pytest.raises(ValueError, match="unknown correction kinds"):
        find_mismatches({}, measurements, kinds=["colour"])


def test_same_seed_gives_the_same_variant(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", [(50, 70)])
    correction = derive_correction(
        {"size_divisor": 32}, read_image_measurements(root), name="fix", seed=SEED
    )

    first = _apply(root, correction, tmp_path / "a")
    second = _apply(root, correction, tmp_path / "b")

    assert (first / "images/0.png").read_bytes() == (
        second / "images/0.png"
    ).read_bytes()
    assert (first / "annotations/0.txt").read_text() == (
        second / "annotations/0.txt"
    ).read_text()
