"""Load replay_probe digest reports and find (recipe, item) pairs that differ."""

import json
from pathlib import Path

import pandas as pd

DIGESTS = ("image", "mask", "params")
COLUMNS = ["recipe", "item", *DIGESTS, "error"]


def load_report(out: Path, label: str) -> dict:
    """Read the pass-1 report of one run.

    Parameters
    ----------
    out : Path
        Probe output directory that holds one sub-directory per run label.
    label : str
        Run label.

    Returns
    -------
    dict
        Parsed ``OUT/LABEL/report.json``.
    """
    return json.loads((out / label / "report.json").read_text())


def digest_table(report: dict) -> pd.DataFrame:
    """Flatten a report into one row per (recipe, item).

    A recipe that failed to build gets one row per item, carrying the build error.

    Parameters
    ----------
    report : dict
        Parsed pass-1 report.

    Returns
    -------
    pandas.DataFrame
        Columns ``recipe``, ``item``, ``image``, ``mask``, ``params``, ``error``.
    """
    rows = []
    for recipe, data in report["recipes"].items():
        if "error" in data:
            rows += [
                {"recipe": recipe, "item": item, "error": data["error"]}
                for item in report["items"]
            ]
            continue
        rows += [
            {"recipe": recipe, "item": item, **result}
            for item, result in data["results"].items()
        ]
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def compare_digests(ref: dict, other: dict) -> pd.DataFrame:
    """Join two runs on the items both processed and flag differing digests.

    Emulated runs process a prefix of the reference items, so the join keeps
    only items present in ``other``.

    Parameters
    ----------
    ref, other : dict
        Parsed pass-1 reports.

    Returns
    -------
    pandas.DataFrame
        One row per (recipe, item) with ``*_ref`` and ``*_other`` digests,
        boolean ``image_differs``, ``mask_differs``, ``params_differs``,
        ``errored`` and ``differs``.
    """
    a = digest_table(ref)
    a = a[a["item"].isin(other["items"])]
    merged = a.merge(
        digest_table(other),
        on=["recipe", "item"],
        how="left",
        suffixes=("_ref", "_other"),
    )
    merged["errored"] = merged["error_ref"].notna() | merged["error_other"].notna()
    for key in DIGESTS:
        merged[f"{key}_differs"] = ~merged["errored"] & (
            merged[f"{key}_ref"] != merged[f"{key}_other"]
        )
    merged["differs"] = merged[[f"{key}_differs" for key in DIGESTS]].any(axis=1)
    return merged


def differing_pairs(comparison: pd.DataFrame) -> list[list[str]]:
    """Return ``[recipe, item]`` pairs whose digests differ.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Output of :func:`compare_digests`.

    Returns
    -------
    list of list of str
        Pairs in the JSON format that ``replay_probe.py --only`` reads.
    """
    return comparison.loc[comparison["differs"], ["recipe", "item"]].values.tolist()
