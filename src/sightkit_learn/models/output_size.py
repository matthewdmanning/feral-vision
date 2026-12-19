"""Training output sizes for a model architecture, by name."""

from __future__ import annotations

from typing import Any

# Names that source adapters understand; a source may define its own others.
CLASSES = "classes"
KEYPOINTS = "keypoints"


def output_size(architecture: Any) -> dict[str, int]:
    """Use this function to read an architecture's training output sizes, including the legacy num_classes.

    Parameters
    ----------
    architecture : Mapping or DictConfig
        A ``SourceConfig``-shaped node with optional ``output_size`` and
        ``num_classes``.

    Returns
    -------
    dict[str, int]
        Sizes by name. ``num_classes`` counts as ``classes``; an empty result
        keeps the source's pretrained head.

    Raises
    ------
    ValueError
        If a size is not a positive integer, or ``num_classes`` disagrees with
        ``output_size.classes``.
    """
    sizes = {
        str(key): value
        for key, value in dict(architecture.get("output_size") or {}).items()
    }
    legacy = architecture.get("num_classes")
    if legacy is not None:
        if CLASSES in sizes and sizes[CLASSES] != legacy:
            raise ValueError(
                f"num_classes={legacy} disagrees with output_size.classes="
                f"{sizes[CLASSES]}; keep only output_size"
            )
        sizes.setdefault(CLASSES, legacy)
    for key, value in sizes.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"output_size.{key} must be a positive integer, not {value!r}"
            )
    return sizes


def require_supported(sizes: dict[str, int], supported: set[str], source: str) -> None:
    """Use this function to reject output sizes a source cannot apply, instead of ignoring them."""
    unsupported = sorted(set(sizes) - supported)
    if unsupported:
        raise ValueError(
            f"{source} cannot set output_size {unsupported}; it supports "
            f"{sorted(supported) or 'none'}"
        )
