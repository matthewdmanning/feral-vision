"""Define an augmentation that makes a Dataset fit the model it will train.

The image sizes and channels of a Dataset are compared with the facts that the
model config states in ``model.details``. Nothing else is a source of a
requirement: no table, no default, and no model run. A fact that the model config
leaves unset is not corrected.

The result is an augmentation config, with the name, seed, and Albumentations
operations of :class:`~sightkit_learn.config.schema.AugmentationConfig`. Applying
it with :func:`~sightkit_learn.data.augmentations.materialize_detection_variant`
makes a new Dataset Variant, which DVC then registers.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from omegaconf import OmegaConf

from sightkit_learn.config.schema import ArchitectureDetails
from sightkit_learn.data.image_measurements import ImageMeasurement

CORRECTION_KINDS = ("size", "channels")


@dataclass(frozen=True)
class Mismatch:
    """Images that break one fact of ``model.details``.

    Parameters
    ----------
    kind : {"size", "channels"}
        Which correction can fix it.
    rule : str
        The ``model.details`` fact that the images break, such as ``size_divisor``.
    images : int
        How many images break it.
    detail : str
        What was compared.
    """

    kind: str
    rule: str
    images: int
    detail: str


def _facts(details: Any) -> Any:
    """Read ``model.details`` onto its schema, which rejects misspelled facts."""
    return OmegaConf.merge(OmegaConf.structured(ArchitectureDetails), details or {})


def find_mismatches(
    details: Any,
    measurements: Sequence[ImageMeasurement],
    kinds: Collection[str] = CORRECTION_KINDS,
) -> list[Mismatch]:
    """Use this function to list the model facts that the measured images break.

    Parameters
    ----------
    details : Any
        ``model.details``, an :class:`~sightkit_learn.config.schema.ArchitectureDetails`
        or a config node or mapping of that shape. Unset facts are not compared.
    measurements : Sequence[ImageMeasurement]
        The images, from
        :func:`~sightkit_learn.data.image_measurements.read_image_measurements`.
    kinds : Collection[str]
        Which of ``CORRECTION_KINDS`` to compare.

    Returns
    -------
    list[Mismatch]
        One entry for each broken fact; empty when every image fits.

    Raises
    ------
    ValueError
        If a kind is unknown.
    """
    unknown = set(kinds) - set(CORRECTION_KINDS)
    if unknown:
        raise ValueError(f"unknown correction kinds {sorted(unknown)}")
    facts, found = _facts(details), []
    if "size" in kinds:
        size, smallest = facts.input_size, facts.min_input_size
        if facts.fixed_input_size and size is not None:
            wrong = sum((m.height, m.width) != tuple(size) for m in measurements)
            if wrong:
                found.append(
                    Mismatch(
                        "size",
                        "fixed_input_size",
                        wrong,
                        f"model accepts only input_size {list(size)} (height, width)",
                    )
                )
        if smallest is not None:
            wrong = sum(
                m.height < smallest[0] or m.width < smallest[1] for m in measurements
            )
            if wrong:
                found.append(
                    Mismatch(
                        "size",
                        "min_input_size",
                        wrong,
                        f"model needs at least {list(smallest)} (height, width)",
                    )
                )
        divisor = facts.size_divisor
        if divisor is not None:
            wrong = sum(
                bool(m.height % divisor or m.width % divisor) for m in measurements
            )
            if wrong:
                found.append(
                    Mismatch(
                        "size",
                        "size_divisor",
                        wrong,
                        f"each side must be a multiple of {divisor}",
                    )
                )
    if "channels" in kinds and facts.in_channels is not None:
        wrong = sum(m.channels != facts.in_channels for m in measurements)
        if wrong:
            found.append(
                Mismatch(
                    "channels",
                    "in_channels",
                    wrong,
                    f"model takes {facts.in_channels} channel(s)",
                )
            )
    return found


def derive_correction(
    details: Any,
    measurements: Sequence[ImageMeasurement],
    *,
    name: str,
    seed: int,
    kinds: Collection[str] = CORRECTION_KINDS,
) -> dict[str, Any] | None:
    """Use this function to define the augmentation that fixes the mismatches.

    Every target comes from ``details``. A fixed input size is reached by
    shrinking the image to fit and then padding it, so boxes keep their shape.
    A minimum size or a side multiple is reached by padding only. Channels are
    converted to ``in_channels``.

    Parameters
    ----------
    details : Any
        ``model.details``.
    measurements : Sequence[ImageMeasurement]
        The images to compare.
    name : str
        Name of the augmentation config.
    seed : int
        Seed of the augmentation, recorded with the Variant.
    kinds : Collection[str]
        Which of ``CORRECTION_KINDS`` to correct.

    Returns
    -------
    dict[str, Any] or None
        ``name``, ``seed`` and ``ops`` of an augmentation config, or ``None`` when
        every image already fits.
    """
    mismatches = find_mismatches(details, measurements, kinds)
    rules = {m.rule for m in mismatches}
    if not rules:
        return None
    facts, ops = _facts(details), []
    if "fixed_input_size" in rules:
        height, width = facts.input_size
        ops.append({"name": "LongestMaxSize", "max_size_hw": [height, width]})
        ops.append({"name": "PadIfNeeded", "min_height": height, "min_width": width})
    else:
        if "min_input_size" in rules:
            height, width = facts.min_input_size
            ops.append(
                {"name": "PadIfNeeded", "min_height": height, "min_width": width}
            )
        if "size_divisor" in rules:
            ops.append(
                {
                    "name": "PadIfNeeded",
                    "min_height": None,
                    "min_width": None,
                    "pad_height_divisor": facts.size_divisor,
                    "pad_width_divisor": facts.size_divisor,
                }
            )
    if "in_channels" in rules:
        if facts.in_channels == 1:
            ops.append({"name": "ToGray", "num_output_channels": 1, "p": 1.0})
        elif facts.in_channels == 3:
            ops.append({"name": "ToRGB", "num_output_channels": 3, "p": 1.0})
        else:
            raise ValueError(
                f"model.details.in_channels is {facts.in_channels}; only 1 or 3"
                " channels can be corrected"
            )
    return {"name": name, "seed": seed, "ops": ops}
