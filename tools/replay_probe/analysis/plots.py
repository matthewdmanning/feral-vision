"""Figures for replay sensitivity: heatmaps, parameter drift and example differences."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402

from .summary import pivot  # noqa: E402
from .values import Replay  # noqa: E402

# One-hue sequential ramp (light to dark) and text inks from the dataviz palette.
BLUE_RAMP = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]  # fmt: skip
TEXT_PRIMARY, TEXT_SECONDARY, SURFACE = "#191919", "#666666", "#ffffff"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP).with_extremes(
    bad=SURFACE
)


def _style(ax: plt.Axes) -> None:
    """Make spines and ticks recessive."""
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT_PRIMARY, length=0)


def _grid(ax: plt.Axes, shape: tuple[int, int]) -> None:
    """Draw a 2 px surface gap between heatmap cells."""
    ax.set_xticks(np.arange(shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)


def _axis_labels(long: pd.DataFrame) -> list[str]:
    """Label each axis column with its run label and, in brackets, its item count."""
    items = long.groupby("axis", observed=True)["compared"].max()
    return [f"{axis} ({n:.0f})" for axis, n in items.items()]


def sensitivity_heatmaps(long: pd.DataFrame, recipes: list[str], path: Path) -> None:
    """Draw how often and how much each recipe changes on each axis.

    Left panel: share of items whose image, mask or parameters differ from the
    reference. Right panel: largest absolute pixel difference (log scale),
    annotated; white cells are identical.

    Parameters
    ----------
    long : pandas.DataFrame
        Output of :func:`analysis.summary.combine`.
    recipes : list of str
        Rows, most sensitive first.
    path : Path
        PNG to write.
    """
    share = pivot(long, "share_differing", recipes).to_numpy(dtype=float)
    max_abs = pivot(long, "max_abs", recipes).to_numpy(dtype=float)
    labels = _axis_labels(long)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 0.24 * len(recipes) + 2.2), sharey=True, layout="constrained"
    )
    panels = (
        (left, np.ma.masked_equal(share, 0), Normalize(0, 1), "Share of items that differ (white = identical)"),
        (right, np.ma.masked_equal(max_abs, 0), LogNorm(1, 255), "Largest pixel difference (grey levels)"),
    )  # fmt: skip
    for ax, data, norm, title in panels:
        image = ax.imshow(data, cmap=SEQUENTIAL, norm=norm, aspect="auto")
        ax.set_xticks(
            range(len(labels)),
            labels=labels,
            fontsize=8,
            rotation=60,
            ha="left",
            rotation_mode="anchor",
        )
        ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
        ax.set_yticks(range(len(recipes)), labels=recipes, fontsize=8)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=10, loc="left")
        _style(ax)
        _grid(ax, data.shape)
        bar = fig.colorbar(image, ax=ax, shrink=0.5, aspect=30)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    for (row, col), value in np.ndenumerate(max_abs):
        if value:
            ink = SURFACE if LogNorm(1, 255)(value) > 0.55 else TEXT_PRIMARY
            right.text(
                col,
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color=ink,
            )
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def parameter_drift(fields: pd.DataFrame, path: Path) -> None:
    """Plot the largest relative difference of each differing parameter field.

    Parameters
    ----------
    fields : pandas.DataFrame
        Concatenated output of :func:`analysis.params.measure` over all axes.
    path : Path
        PNG to write.
    """
    drift = (
        fields.assign(name=fields["transform"] + "." + fields["field"])
        .groupby("name")["max_rel"]
        .max()
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(drift) + 1.2), layout="constrained")
    ax.hlines(drift.index, drift.min() / 10, drift, color=BLUE_RAMP[3], linewidth=2)
    ax.plot(drift, drift.index, "o", color=BLUE_RAMP[9], markersize=8)
    ax.axvline(
        np.finfo(np.float32).eps, color=TEXT_SECONDARY, linewidth=1, linestyle=":"
    )
    ax.text(
        np.finfo(np.float32).eps, len(drift) - 0.5, " float32 epsilon",
        color=TEXT_SECONDARY, fontsize=8, va="bottom",
    )  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Largest relative difference, any item, any axis", color=TEXT_PRIMARY)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    _style(ax)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def example_difference(
    ref: Replay, other: Replay, title: str, path: Path, zoom: int = 48
) -> None:
    """Show a reference replay, the other replay and their per-pixel difference.

    When under 1 % of pixels differ, every panel is cropped to ``2 * zoom``
    pixels around the largest difference so the changed pixels are visible.

    Parameters
    ----------
    ref, other : Replay
        Two replays of one item; images are BGR as OpenCV returns them.
    title : str
        Figure title.
    path : Path
        PNG to write.
    zoom : int
        Half-width of the crop window, in pixels.
    """
    diff = np.abs(ref.image.astype(np.int16) - other.image.astype(np.int16))
    diff = diff.reshape(*diff.shape[:2], -1).max(axis=2)
    window = (slice(None), slice(None))
    if np.count_nonzero(diff) < 0.01 * diff.size:
        row, col = np.unravel_index(np.argmax(diff), diff.shape)
        window = (
            slice(max(row - zoom, 0), row + zoom),
            slice(max(col - zoom, 0), col + zoom),
        )
        title += f" (zoomed to {2 * zoom} px around the largest difference)"
    diff = diff[window]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, image, name in (
        (axes[0], ref.image, "Reference"),
        (axes[1], other.image, "Other"),
    ):
        image = image[window]
        ax.imshow(
            image[..., ::-1] if image.ndim == 3 else image,
            cmap="gray",
            interpolation="nearest",
        )
        ax.set_title(name, color=TEXT_PRIMARY, fontsize=10, loc="left")
    shown = axes[2].imshow(
        np.ma.masked_equal(diff, 0),
        cmap=SEQUENTIAL,
        vmin=1,
        vmax=max(int(diff.max()), 2),
        interpolation="nearest",
    )
    axes[2].set_title(
        "|difference|, white = equal", color=TEXT_PRIMARY, fontsize=10, loc="left"
    )
    bar = fig.colorbar(shown, ax=axes[2], shrink=0.8)
    bar.outline.set_visible(False)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        _style(ax)
    # Frame the difference panel: it is mostly white, so its extent is otherwise invisible.
    axes[2].spines[:].set_visible(True)
    axes[2].spines[:].set_color("#d0d0d0")
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=11, x=0.01, ha="left")
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
