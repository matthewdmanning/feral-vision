"""Convert images that the built-in loader cannot read into PNG or JPEG.

This is a step of the Data workflow, between acquisition and publication. It
reads one workspace, ``payload/`` with its sibling ``dataset-input.json``, and
writes another. The source stays unchanged.

Every converted image is 8-bit, because training scales only 8-bit pixels to 0
to 1. An image that would lose data stops the conversion before anything is
written, unless the configuration accepts that loss.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
import pillow_heif
from PIL import ExifTags, Image, ImageOps

from sightkit_learn.config.requirements import UNREADABLE_IMAGE_SUFFIXES
from sightkit_learn.config.schema import ImageFormat, ImageLoss
from sightkit_learn.data.acquisition import INPUT_RECORD_NAME, PAYLOAD_DIRNAME
from sightkit_learn.utils import get_logger

logger = get_logger(__name__)

pillow_heif.register_heif_opener()  # Pillow itself reads BMP, TIFF, and AVIF

_SUFFIXES = {ImageFormat.png: ".png", ImageFormat.jpeg: ".jpg"}


def convert_images(
    source: Path,
    destination: Path,
    *,
    image_format: ImageFormat,
    quality: int,
    accept_loss: Collection[ImageLoss] = (),
) -> Path:
    """Copy a workspace, converting its BMP, TIFF, AVIF, and HEIC images.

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
    accept_loss : Collection[ImageLoss], optional
        Data that converted images may lose. Each loss is logged.

    Returns
    -------
    Path
        The converted Dataset, ``destination / "payload"``.

    Raises
    ------
    FileExistsError
        If ``destination`` exists.
    ValueError
        If no image needs conversion, two images would get the same name, an
        image would lose data that ``accept_loss`` does not list, or its color
        mode is not supported.
    """
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite a workspace: {destination}")
    payload = source / PAYLOAD_DIRNAME
    record = json.loads((source / INPUT_RECORD_NAME).read_text())
    files = sorted(path for path in payload.rglob("*") if path.is_file())
    targets = _target_paths(files, payload, _SUFFIXES[image_format])
    converted = [file for file in files if targets[file].suffix != file.suffix]
    if not converted:
        raise ValueError(f"No BMP, TIFF, AVIF, or HEIC image in {payload / 'images'}")

    losses = _find_losses(converted, image_format)
    _require_accepted(losses, accept_loss)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".convert-"
    ) as scratch:
        staged = Path(scratch) / "workspace"
        rotated = 0
        for file, target in targets.items():
            output = staged / PAYLOAD_DIRNAME / target
            output.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == file.suffix:
                shutil.copyfile(file, output)
            else:
                rotated += _convert_image(file, output, image_format, quality)
        record["image_conversion"] = {
            "format": image_format.value,
            "quality": quality if image_format is ImageFormat.jpeg else None,
            "accept_loss": sorted(loss.value for loss in accept_loss),
            "converted_images": dict(
                Counter(file.suffix.lower() for file in converted)
            ),
            "images_with_loss": {
                loss.value: len(paths) for loss, paths in losses.items()
            },
            "rotated_images": rotated,
            "random_seed": None,
        }
        (staged / INPUT_RECORD_NAME).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staged, destination)

    if rotated:
        logger.warning(
            "Applied the EXIF orientation of %d images. Check that their boxes and"
            " masks match the upright image",
            rotated,
        )
    logger.info("Converted %d images into %s", len(converted), destination)
    return destination / PAYLOAD_DIRNAME


def _target_paths(files: list[Path], payload: Path, suffix: str) -> dict[Path, Path]:
    """Map each file to its path in the new payload, and reject a shared path."""
    images = payload / "images"
    targets: dict[Path, Path] = {}
    owners: dict[Path, Path] = {}
    for file in files:
        target = file.relative_to(payload)
        if images in file.parents and file.suffix.lower() in UNREADABLE_IMAGE_SUFFIXES:
            target = target.with_suffix(suffix)
        if target in owners:
            raise ValueError(
                f"{owners[target].name} and {file.name} would both become {target}"
            )
        owners[target] = file
        targets[file] = target
    return targets


def _find_losses(
    files: list[Path], image_format: ImageFormat
) -> dict[ImageLoss, list[Path]]:
    """Group images by the data that they would lose, reading only file headers."""
    losses: dict[ImageLoss, list[Path]] = {}
    for file in files:
        with Image.open(file) as image:
            found = {
                ImageLoss.pages: getattr(image, "n_frames", 1) > 1,
                ImageLoss.transparency: image_format is ImageFormat.jpeg
                and image.has_transparency_data,
                ImageLoss.cmyk: image.mode == "CMYK",
                ImageLoss.bit_depth: _bit_depth(file, image) > 8,
            }
        for loss, lost in found.items():
            if lost:
                losses.setdefault(loss, []).append(file)
    return losses


def _bit_depth(file: Path, image: Image.Image) -> int:
    """Return the bits per channel in the file, which Pillow's mode can hide."""
    if image.format == "TIFF":
        tags: Any = getattr(image, "tag_v2")
        return max(tags.get(ExifTags.Base.BitsPerSample, (1,)))
    if image.format == "AVIF":  # Pillow reads AVIF as 8-bit without a message
        return pillow_heif.open_heif(file).info["bit_depth"]
    return image.info.get("bit_depth", 8)


def _require_accepted(
    losses: dict[ImageLoss, list[Path]], accept_loss: Collection[ImageLoss]
) -> None:
    """Log every accepted loss, and raise one error that names all the others."""
    messages = {
        ImageLoss.pages: "have more than one page, and only the main one is kept",
        ImageLoss.transparency: "are transparent, which JPEG cannot store",
        ImageLoss.cmyk: "are CMYK, and become RGB with approximate colors",
        ImageLoss.bit_depth: "have more than 8 bits per channel, and keep the top 8",
    }
    refused = []
    for loss, files in losses.items():
        message = f"{len(files)} images {messages[loss]}, such as {files[0].name}"
        if loss in accept_loss:
            logger.warning("%s", message)
        else:
            refused.append(f"{message} [{loss.value}]")
    if refused:
        raise ValueError(
            "Conversion would lose data: "
            + "; ".join(refused)
            + ". Nothing was written. To accept a loss, add its name in brackets to"
            " conversion.accept_loss"
        )


def _convert_image(
    file: Path, output: Path, image_format: ImageFormat, quality: int
) -> bool:
    """Write one upright 8-bit image; return whether an orientation was applied."""
    with Image.open(file) as image:
        # Read the tag first: Pillow applies and removes it when it loads a TIFF.
        rotated = image.getexif().get(ExifTags.Base.Orientation, 1) != 1
        profile = image.info.get("icc_profile")
        upright = ImageOps.exif_transpose(image)
    if upright.mode.startswith("I;16"):
        upright = Image.fromarray((np.asarray(upright) >> 8).astype(np.uint8))
    elif upright.mode == "1":
        upright = upright.convert("L")
    elif upright.mode in {"P", "PA"}:
        upright = upright.convert("RGBA" if upright.has_transparency_data else "RGB")
    elif upright.mode == "CMYK":
        upright, profile = upright.convert("RGB"), None  # the profile is for CMYK
    if upright.mode not in {"L", "LA", "RGB", "RGBA"}:
        raise ValueError(f"Color mode {upright.mode} is not supported: {file}")

    if image_format is ImageFormat.jpeg:
        opaque = upright.convert("L" if upright.mode in {"L", "LA"} else "RGB")
        opaque.save(output, "JPEG", quality=quality, icc_profile=profile)
    else:
        upright.save(output, "PNG", icc_profile=profile)
    return rotated
