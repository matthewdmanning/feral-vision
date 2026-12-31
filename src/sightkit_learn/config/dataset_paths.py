"""Checks that the paths and file names of a recipe match the files of a Dataset."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from omegaconf import OmegaConf

from sightkit_learn.config.requirements import Finding

DATA_ROOT = "${data.root}"
DEFAULT_IMAGE_FOLDER = "images"
# Column names that a CSV label list can use for the image file name.
CSV_NAME_COLUMNS = ("file_name", "filename", "image", "image_path", "path", "file")


@dataclass(frozen=True)
class RecipePath:
    """A path under ``data.root`` that ``train.dataloader`` names.

    Parameters
    ----------
    path : PurePosixPath
        Path below the Dataset payload, such as ``annotations/train.json``.
    siblings : tuple[PurePosixPath, ...]
        Other paths from the same mapping or list, such as an image folder.
    """

    path: PurePosixPath
    siblings: tuple[PurePosixPath, ...] = ()


def list_recipe_paths(cfg: Any) -> list[RecipePath]:
    """Collect the paths below ``data.root`` in ``train.dataloader``.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.

    Returns
    -------
    list[RecipePath]
        One entry per path, in recipe order. ``data.root`` alone is skipped.
        Empty when the recipe has no ``train.dataloader``.
    """
    if cfg.train.dataloader is None:
        return []
    found: list[RecipePath] = []

    def walk(node: Any) -> None:
        children = node.values() if isinstance(node, dict) else node
        group = [
            PurePosixPath(child.removeprefix(f"{DATA_ROOT}/"))
            for child in children
            if isinstance(child, str) and child.startswith(f"{DATA_ROOT}/")
        ]
        for path in group:
            found.append(RecipePath(path, tuple(p for p in group if p != path)))
        for child in children:
            if isinstance(child, (dict, list)):
                walk(child)

    walk(OmegaConf.to_container(cfg.train.dataloader, resolve=False))
    return found


def _exists(path: PurePosixPath, files: Iterable[str]) -> bool:
    """Return whether ``path`` is a payload file or a folder that holds one."""
    return any(f == str(path) or f.startswith(f"{path}/") for f in files)


def check_recipe_paths(cfg: Any, files: Iterable[str]) -> Finding:
    """Check that each path under ``data.root`` in ``train.dataloader`` exists.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    files : Iterable[str]
        Dataset files as paths below its payload, such as ``images/a.jpg``.

    Returns
    -------
    Finding
        ``FAIL`` naming the first missing path and the number of missing paths.
    """
    name, files = "recipe_paths", list(files)
    paths = list_recipe_paths(cfg)
    if not paths:
        return Finding(name, "PASS", "train.dataloader names no path under data.root")
    missing = [item.path for item in paths if not _exists(item.path, files)]
    if missing:
        return Finding(
            name,
            "FAIL",
            f"{len(missing)} of {len(paths)} paths under data.root are not in the"
            f" Dataset; the first is {missing[0]}",
        )
    return Finding(name, "PASS", f"all {len(paths)} paths under data.root exist")


def list_label_files(cfg: Any, files: Iterable[str]) -> list[str]:
    """List the COCO JSON and CSV label files that the recipe reads.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    files : Iterable[str]
        Dataset files as paths below its payload.

    Returns
    -------
    list[str]
        Payload files with a ``.json`` or ``.csv`` suffix named by the recipe.
        A missing file is left to :func:`check_recipe_paths`.
    """
    files = set(files)
    return [
        str(item.path)
        for item in list_recipe_paths(cfg)
        if item.path.suffix.lower() in {".json", ".csv"} and str(item.path) in files
    ]


def _image_folder(item: RecipePath, files: Iterable[str]) -> PurePosixPath:
    """Return the image folder that a label list names, or ``images``."""
    files = list(files)
    for sibling in item.siblings:
        if sibling.suffix == "" and _exists(sibling, files):
            return sibling
    return PurePosixPath(DEFAULT_IMAGE_FOLDER)


def _listed_names(path: Path, label: str) -> tuple[list[str], str | None]:
    """Read the image file names of a COCO JSON or CSV label list.

    Returns
    -------
    tuple[list[str], str | None]
        The names, and the reason that none could be read, or ``None``.
    """
    if PurePosixPath(label).suffix.lower() == ".json":
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return [], f"is not valid JSON: {exc}"
        images = content.get("images") if isinstance(content, dict) else None
        if not isinstance(images, list):
            return [], "has no COCO images list"
        return [str(i["file_name"]) for i in images if "file_name" in i], None
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {column.strip().lower(): column for column in reader.fieldnames or []}
        column = next((columns[c] for c in CSV_NAME_COLUMNS if c in columns), None)
        if column is None:
            return [], f"has none of the columns {', '.join(CSV_NAME_COLUMNS)}"
        return [row[column] for row in reader if row.get(column)], None


def check_label_file_names(
    cfg: Any, files: Iterable[str], labels: Mapping[str, Path]
) -> Finding:
    """Check that each image that a label list names exists in its image folder.

    Parameters
    ----------
    cfg : Any
        Composed recipe with ``train``.
    files : Iterable[str]
        Dataset files as paths below its payload.
    labels : Mapping[str, Path]
        Local copy of each file from :func:`list_label_files`.

    Returns
    -------
    Finding
        ``FAIL`` naming the first missing image and the number of missing images.
        ``FAIL`` also when a list has no image names to read. The image folder is the
        folder that the recipe names next to the list, or ``images``.
    """
    name, files = "label_file_names", set(files)
    items = {str(i.path): i for i in list_recipe_paths(cfg)}
    missing: list[str] = []
    unread: list[str] = []
    total = 0
    for label, local in labels.items():
        names, reason = _listed_names(local, label)
        if reason is not None:
            unread.append(f"{label} {reason}")
            continue
        folder = _image_folder(items[label], files)
        total += len(names)
        missing += [f"{folder / n}" for n in names if f"{folder / n}" not in files]
    problems = []
    if missing:
        problems.append(
            f"{len(missing)} of {total} images named in label lists are not in the"
            f" Dataset; the first is {missing[0]}. A converted image keeps its old"
            " name in the list"
        )
    problems += [
        f"{item}, so its image names cannot be checked; fix the list or remove it"
        " from train.dataloader"
        for item in unread
    ]
    if problems:
        return Finding(name, "FAIL", "; ".join(problems))
    return Finding(
        name, "PASS", f"all {total} images in {len(labels)} label lists exist"
    )
