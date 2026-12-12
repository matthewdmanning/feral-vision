"""Collapse per-item comparisons into per-recipe, per-axis summaries."""

import numpy as np
import pandas as pd

VALUE_COLUMNS = [
    "max_abs",
    "mae",
    "pct_pixels_changed",
    "psnr",
    "mask_pixels_changed",
    "mask_pct_changed",
    "shape_mismatch",
]


def recipe_summary(comparison: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Summarise one axis (reference run versus one other run) per recipe.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Output of :func:`analysis.reports.compare_digests`.
    values : pandas.DataFrame
        Output of :func:`analysis.values.measure` for the differing pairs.

    Returns
    -------
    pandas.DataFrame
        Indexed by recipe. Counts: ``compared``, ``errored``, ``differing``,
        ``image_differs``, ``mask_differs``, ``params_differs``,
        ``share_differing``. Values over differing items: ``max_abs``,
        ``max_pct_pixels_changed``, ``mean_pct_pixels_changed``, ``min_psnr``,
        ``max_mask_pixels_changed``, ``shape_mismatches``. Recipes without
        differing items get 0 differences and infinite PSNR.
    """
    flags = comparison.assign(ok=~comparison["errored"])
    counts = flags.groupby("recipe").agg(
        compared=("ok", "sum"),
        errored=("errored", "sum"),
        differing=("differs", "sum"),
        image_differs=("image_differs", "sum"),
        mask_differs=("mask_differs", "sum"),
        params_differs=("params_differs", "sum"),
    )
    counts["share_differing"] = counts["differing"] / counts["compared"].clip(lower=1)
    measured = values.reindex(columns=["recipe", *VALUE_COLUMNS])
    stats = measured.groupby("recipe").agg(
        max_abs=("max_abs", "max"),
        max_pct_pixels_changed=("pct_pixels_changed", "max"),
        mean_pct_pixels_changed=("pct_pixels_changed", "mean"),
        min_psnr=("psnr", "min"),
        max_mask_pixels_changed=("mask_pixels_changed", "max"),
        shape_mismatches=("shape_mismatch", "sum"),
    )
    return counts.join(stats).fillna(
        {
            "max_abs": 0,
            "max_pct_pixels_changed": 0,
            "mean_pct_pixels_changed": 0,
            "min_psnr": np.inf,
            "max_mask_pixels_changed": 0,
            "shape_mismatches": 0,
        }
    )


def combine(summaries: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-axis summaries into one long table.

    Parameters
    ----------
    summaries : dict of str to pandas.DataFrame
        Output of :func:`recipe_summary`, keyed by the other run's label.

    Returns
    -------
    pandas.DataFrame
        Columns ``axis``, ``recipe`` and every summary column, in the order the
        axes were given.
    """
    long = pd.concat(summaries, names=["axis", "recipe"]).reset_index()
    long["axis"] = pd.Categorical(
        long["axis"], categories=list(summaries), ordered=True
    )
    return long


def rank_recipes(long: pd.DataFrame) -> list[str]:
    """Order recipes from most to least sensitive across all axes.

    The score is the summed share of differing items over the axes, with ties
    broken by the largest pixel difference on any axis.

    Parameters
    ----------
    long : pandas.DataFrame
        Output of :func:`combine`.

    Returns
    -------
    list of str
        Recipe names, most sensitive first.
    """
    score = long.groupby("recipe").agg(
        share=("share_differing", "sum"), max_abs=("max_abs", "max")
    )
    return score.sort_values(
        ["share", "max_abs"], ascending=False, kind="stable"
    ).index.tolist()


def pivot(long: pd.DataFrame, column: str, recipes: list[str]) -> pd.DataFrame:
    """Return a recipe-by-axis table of one summary column.

    Parameters
    ----------
    long : pandas.DataFrame
        Output of :func:`combine`.
    column : str
        Summary column to spread across axes.
    recipes : list of str
        Row order.

    Returns
    -------
    pandas.DataFrame
        Rows ``recipes``, columns axes.
    """
    return long.pivot(index="recipe", columns="axis", values=column).loc[recipes]


def cell_text(row: pd.Series) -> str:
    """Format one recipe-axis summary for a Markdown table.

    Parameters
    ----------
    row : pandas.Series
        One row of :func:`combine`.

    Returns
    -------
    str
        ``=`` when nothing differs; otherwise ``k/n``, largest pixel difference
        and largest share of pixels changed, plus mask pixels (``m``) and
        parameter differences (``p``) when present.
    """
    if row["differing"] == 0:
        return "="
    text = f"{row['differing']:.0f}/{row['compared']:.0f} · Δ{row['max_abs']:.0f}"
    text += f" · {row['max_pct_pixels_changed']:.2g}%"
    if row["max_mask_pixels_changed"]:
        text += f" · m{row['max_mask_pixels_changed']:.0f}"
    if row["params_differs"]:
        text += f" · p{row['params_differs']:.0f}"
    return text


def markdown_table(long: pd.DataFrame, recipes: list[str]) -> str:
    """Render the per-axis sensitivity of ``recipes`` as a Markdown table.

    Parameters
    ----------
    long : pandas.DataFrame
        Output of :func:`combine`.
    recipes : list of str
        Rows, in order.

    Returns
    -------
    str
        Markdown table with one column per axis.
    """
    cells = long.assign(cell=long.apply(cell_text, axis=1))
    return pivot(cells, "cell", recipes).to_markdown()
