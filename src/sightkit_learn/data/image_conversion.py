"""Convert images that the built-in loader cannot read into PNG or JPEG.

This is a step of the Data workflow, between acquisition and publication. It
reads one workspace, ``payload/`` with its sibling ``dataset-input.json``, and
writes another. The source stays unchanged.

HEIC images are not converted here: convert them before they join the workspace.
PNG keeps 16-bit gray images. Other data that the output cannot hold is dropped,
logged, and counted in the new record.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from sightkit_learn.config.requirements import CONVERTIBLE_IMAGE_SUFFIXES, HEIC_SUFFIXES
from sightkit_learn.config.schema import ImageFormat
from sightkit_learn.data.acquisition import INPUT_RECORD_NAME, PAYLOAD_DIRNAME
from sightkit_learn.utils import get_logger

logger = get_logger(__name__)

_SUFFIXES = {ImageFormat.png: ".png", ImageFormat.jpeg: ".jpg"}


def convert_images(
    source: Path,
    destination: Path,
    *,
    image_format: ImageFormat,
    quality: int,
) -> Path:
    """Copy a workspace, converting its BMP, TIFF, and AVIF images.

    Each converted image keeps its folder and file stem, so it still matches its
    annotation file. All other files are copied unchanged. An EXIF orientation is
    applied to the pixels, so annotations must describe the upright image, as
    image viewers show it. Otherwise the pixel size stays the same.

    Parameters
    ----------
    source : Path
        Workspace with ``payload/images/`` and ``dataset-input.json``.
    destination : Path
        Workspace to create. Its ``dataset-input.json`` is the source record plus
        ``image_conversion``: the settings and the number of images changed.
    image_format : ImageFormat
        Format of the converted images. PNG loses no detail.
    quality : int
        JPEG quality, from 0 to 95. PNG ignores it.

    Returns
    -------
    Path
        The converted Dataset, ``destination / "payload"``.

    Raises
    ------
    FileExistsError
        If ``destination`` exists.
    ValueError
        If no image needs conversion, an image is HEIC, two images would get the
        same name, or a color mode is not supported.
    """
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite a workspace: {destination}")
    payload = source / PAYLOAD_DIRNAME
    record = json.loads((source / INPUT_RECORD_NAME).read_text())
    files = sorted(path for path in payload.rglob("*") if path.is_file())
    heic = [
        file
        for file in files
        if payload / "images" in file.parents and file.suffix.lower() in HEIC_SUFFIXES
    ]
    if heic:
        raise ValueError(
            f"Convert {len(heic)} HEIC images with another tool first,"
            f" such as {heic[0].name}"
        )
    targets = _target_paths(files, payload, _SUFFIXES[image_format])
    converted = [file for file in files if targets[file].suffix != file.suffix]
    if not converted:
        raise ValueError(f"No BMP, TIFF, or AVIF image in {payload / 'images'}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".convert-"
    ) as scratch:
        staged = Path(scratch) / "workspace"
        changes: Counter[str] = Counter()
        for file, target in targets.items():
            output = staged / PAYLOAD_DIRNAME / target
            output.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == file.suffix:
                shutil.copyfile(file, output)
            else:
                changes.update(_convert_image(file, output, image_format, quality))
        record["image_conversion"] = {
            "format": image_format.value,
            "quality": quality if image_format is ImageFormat.jpeg else None,
            "converted_images": dict(
                Counter(file.suffix.lower() for file in converted)
            ),
            "changed_images": dict(changes),
            "random_seed": None,
        }
        (staged / INPUT_RECORD_NAME).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staged, destination)

    for change, count in changes.items():
        logger.warning("%d images %s", count, change)
    logger.info("Converted %d images into %s", len(converted), destination)
    return destination / PAYLOAD_DIRNAME


def _target_paths(files: list[Path], payload: Path, suffix: str) -> dict[Path, Path]:
    """Map each file to its path in the new payload, and reject a shared path."""
    images = payload / "images"
    targets: dict[Path, Path] = {}
    owners: dict[Path, Path] = {}
    for file in files:
        target = file.relative_to(payload)
        if images in file.parents and file.suffix.lower() in CONVERTIBLE_IMAGE_SUFFIXES:
            target = target.with_suffix(suffix)
        if target in owners:
            raise ValueError(
                f"{owners[target].name} and {file.name} would both become {target}"
            )
        owners[target] = file
        targets[file] = target
    return targets


def _exceeds_8_bits(file: Path, image: Image.Image) -> bool:
    """Return whether the file has over 8 bits per channel; Pillow's mode can hide it."""
    if image.format == "TIFF":
        tags: Any = getattr(image, "tag_v2")
        return max(tags.get(ExifTags.Base.BitsPerSample, (1,))) > 8
    if image.format == "AVIF":  # Pillow reads AVIF as 8-bit without a message
        pixels = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        return pixels is not None and pixels.dtype == np.uint16
    return False


def _convert_image(
    file: Path, output: Path, image_format: ImageFormat, quality: int
) -> list[str]:
    """Write one upright image; return what changed besides the file format."""
    jpeg = image_format is ImageFormat.jpeg
    # Pillow 13.0.0 scrambles a rotated, uncompressed gray TIFF that it opens by path.
    with file.open("rb") as stream, Image.open(stream) as image:
        # Read the tag first: Pillow applies and removes it when it loads a TIFF.
        rotated = image.getexif().get(ExifTags.Base.Orientation, 1) != 1
        gray16 = image.mode.startswith("I;16")
        changes = {
            "rotated upright": rotated,
            "extra pages dropped": getattr(image, "n_frames", 1) > 1,
            "transparency dropped": jpeg and image.has_transparency_data,
            "CMYK changed to RGB": image.mode == "CMYK",
            "reduced to 8 bits": _exceeds_8_bits(file, image) and (jpeg or not gray16),
        }
        profile = image.info.get("icc_profile")
        upright = ImageOps.exif_transpose(image)
    if gray16 and jpeg:
        upright = Image.fromarray((np.asarray(upright) >> 8).astype(np.uint8))
    elif upright.mode == "1":
        upright = upright.convert("L")
    elif upright.mode in {"P", "PA"}:
        upright = upright.convert("RGBA" if upright.has_transparency_data else "RGB")
    elif upright.mode == "CMYK":
        upright, profile = upright.convert("RGB"), None  # the profile is for CMYK
    if upright.mode not in {"L", "LA", "RGB", "RGBA", "I;16", "I;16B"}:
        raise ValueError(f"Color mode {upright.mode} is not supported: {file}")

    if jpeg:
        opaque = upright.convert("L" if upright.mode in {"L", "LA"} else "RGB")
        opaque.save(output, "JPEG", quality=quality, icc_profile=profile)
    else:
        upright.save(output, "PNG", icc_profile=profile)
    return [change for change, happened in changes.items() if happened]
