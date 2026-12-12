"""Measure image and mask differences between two pass-2 replays of the same items."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

from .params import field_differences


class Replay(NamedTuple):
    """Arrays and applied parameters saved by ``replay_probe.py --save-full``."""

    image: np.ndarray
    mask: np.ndarray
    params: list


def load_replay(run_dir: Path, recipe: str, item: str) -> Replay:
    """Load one saved replay.

    Parameters
    ----------
    run_dir : Path
        ``OUT/LABEL`` directory of a pass-2 run.
    recipe, item : str
        Recipe name and item file name.

    Returns
    -------
    Replay
        Output image, output mask and applied parameters.
    """
    stem, full = Path(item).stem, run_dir / "full" / recipe
    return Replay(
        np.load(full / f"{stem}.image.npy"),
        np.load(full / f"{stem}.mask.npy"),
        json.loads((full / f"{stem}.params.json").read_text()),
    )


def value_differences(ref: Replay, other: Replay) -> dict:
    """Measure how far two replays of one item are apart.

    Parameters
    ----------
    ref, other : Replay
        The two replays.

    Returns
    -------
    dict
        ``shape_mismatch``; and, when shapes match, ``max_abs`` (0-255),
        ``mae``, ``pct_pixels_changed``, ``psnr`` (dB, infinite when equal),
        ``mask_pixels_changed`` and ``mask_pct_changed``.
    """
    if ref.image.shape != other.image.shape or ref.mask.shape != other.mask.shape:
        return {"shape_mismatch": True}
    diff = np.abs(ref.image.astype(np.int16) - other.image.astype(np.int16))
    pixel_changed = diff.reshape(*diff.shape[:2], -1).any(axis=2)
    mse = mean_squared_error(ref.image, other.image)
    mask_changed = int(np.count_nonzero(ref.mask != other.mask))
    return {
        "shape_mismatch": False,
        "max_abs": int(diff.max()),
        "mae": float(diff.mean()),
        "pct_pixels_changed": float(pixel_changed.mean() * 100),
        "psnr": np.inf
        if mse == 0
        else peak_signal_noise_ratio(ref.image, other.image, data_range=255),
        "mask_pixels_changed": mask_changed,
        "mask_pct_changed": mask_changed / ref.mask.size * 100,
    }


def measure(
    out: Path, ref: str, other: str, pairs: list[list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure value and parameter differences for every differing pair of two runs.

    Each pair's replays are loaded once and feed both measurements.

    Parameters
    ----------
    out : Path
        Probe output directory.
    ref, other : str
        Run labels; both need pass-2 replays of ``pairs``.
    pairs : list of list of str
        ``[recipe, item]`` pairs to measure.

    Returns
    -------
    values : pandas.DataFrame
        One row per pair: ``recipe``, ``item`` and the fields of
        :func:`value_differences`.
    fields : pandas.DataFrame
        One row per differing parameter field per pair: ``recipe``, ``item``
        and the fields of :func:`analysis.params.field_differences`.
    """
    value_rows, field_rows = [], []
    for recipe, item in pairs:
        a = load_replay(out / ref, recipe, item)
        b = load_replay(out / other, recipe, item)
        key = {"recipe": recipe, "item": item}
        value_rows.append({**key, **value_differences(a, b)})
        field_rows += [{**key, **row} for row in field_differences(a.params, b.params)]
    return pd.DataFrame(value_rows), pd.DataFrame(field_rows)
