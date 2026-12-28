"""Record every change to the images of a Dataset, and verify the records.

Only a deterministic program may change Dataset images. It writes a new Dataset
and adds one record of how to repeat the change to ``image-changes.jsonl`` in the
root of that Dataset. Hand edits have no record, so verification rejects them.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

CHANGES = "image-changes.jsonl"
MANIFEST = "dataset-artifact.json"

# Distributions whose version can change pixels.
_PIXEL_PACKAGES = (
    "albumentations",
    "numpy",
    "opencv-python",
    "opencv-python-headless",
    "pillow",
    "torch",
    "torchvision",
)
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProgramRecord:
    """How to repeat a change made by a deterministic program.

    Parameters
    ----------
    operation : str
        Import path of the code that ran.
    settings : dict[str, Any]
        Settings of the run, as JSON types.
    packages : dict[str, str]
        Versions of the packages that can change pixels.
    code_sha256 : str
        Hash of the ``sightkit_learn`` source files.
    code_commit : str or None
        Git commit, ending in ``-dirty`` when the source files differ from it.
        ``None`` when the code is not tracked in a Git checkout.
    input_id : str or None
        Dataset ID of the input, or ``None`` when it is unknown.
    output_id : str or None
        Dataset ID of the output, or ``None`` when the images are not saved.
    """

    operation: str
    settings: dict[str, Any]
    packages: dict[str, str]
    code_sha256: str
    code_commit: str | None
    input_id: str | None
    output_id: str | None


# ---------------------------------------------------------------- Identity
def derive_image_seed(seed: int, path: str) -> int:
    """Return the random seed of one image.

    The seed depends on the image's path, not on its position in a list, so
    adding an image does not change the others.

    Parameters
    ----------
    seed : int
        Seed of the whole run.
    path : str
        Image path relative to its folder, with ``/`` separators.

    Returns
    -------
    int
        Unsigned 32-bit seed.
    """
    digest = hashlib.sha256(f"{seed}:{path}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def hash_dataset_files(root: str | Path) -> dict[str, str]:
    """Hash every data file of a Dataset.

    Parameters
    ----------
    root : str or Path
        Dataset root. Linked folders are followed.

    Returns
    -------
    dict[str, str]
        SHA-256 of each file, by path relative to ``root``. The change records
        and the published manifest are left out.
    """
    root = Path(root)
    files = {
        path.relative_to(root).as_posix(): path
        for folder, _, names in os.walk(root, followlinks=True)
        for path in (Path(folder, name) for name in names)
    }
    names = sorted(name for name in files if _is_dataset_content(name))
    with ThreadPoolExecutor() as pool:
        return dict(
            zip(names, pool.map(_hash_file_contents, (files[name] for name in names)))
        )


def compute_dataset_id(files: Mapping[str, str]) -> str:
    """Return one ID for the contents of a Dataset.

    Parameters
    ----------
    files : Mapping[str, str]
        SHA-256 of each file by relative path, from :func:`hash_dataset_files` or from
        a published manifest.

    Returns
    -------
    str
        SHA-256 over the sorted paths and hashes.
    """
    lines = (
        f"{path}\t{files[path]}\n"
        for path in sorted(files)
        if _is_dataset_content(path)
    )
    return hashlib.sha256("".join(lines).encode()).hexdigest()


# ---------------------------------------------------------------- Records
def describe_program_run(
    operation: str,
    settings: Mapping[str, Any],
    *,
    input_id: str | None,
    output_id: str | None = None,
) -> ProgramRecord:
    """Describe a deterministic change together with the code that made it.

    Parameters
    ----------
    operation : str
        Import path of the code that ran.
    settings : Mapping[str, Any]
        Settings of the run, as JSON types.
    input_id : str or None
        Dataset ID of the input, or ``None`` when it is unknown.
    output_id : str or None
        Dataset ID of the output, or ``None`` when the images are not saved.

    Returns
    -------
    ProgramRecord
        Record with the current package versions and code identity.
    """
    versions = {}
    for package in _PIXEL_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    sources = {
        path.relative_to(_PACKAGE_ROOT).as_posix(): _hash_file_contents(path)
        for path in _PACKAGE_ROOT.rglob("*.py")
    }
    return ProgramRecord(
        operation=operation,
        settings=dict(settings),
        packages=versions,
        code_sha256=compute_dataset_id(sources),
        code_commit=_find_code_commit(),
        input_id=input_id,
        output_id=output_id,
    )


def append_change_record(root: str | Path, record: ProgramRecord) -> None:
    """Add one record to a Dataset. Earlier records are never rewritten.

    Parameters
    ----------
    root : str or Path
        Dataset root.
    record : ProgramRecord
        Record to add.

    Raises
    ------
    ValueError
        If a value is not JSON.
    """
    try:
        line = json.dumps(asdict(record), ensure_ascii=False, allow_nan=False)
    except TypeError as error:
        raise ValueError(f"record values must be JSON types: {error}") from error
    with (Path(root) / CHANGES).open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def read_change_records(root: str | Path) -> list[ProgramRecord]:
    """Read the change records of a Dataset, oldest first.

    Parameters
    ----------
    root : str or Path
        Dataset root.

    Returns
    -------
    list[ProgramRecord]
        Empty when the Dataset has no records.

    Raises
    ------
    ValueError
        If a line is not a valid record.
    """
    path = Path(root) / CHANGES
    if not path.is_file():
        return []
    records: list[ProgramRecord] = []
    lines = path.read_text(encoding="utf-8").split("\n")
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            records.append(ProgramRecord(**json.loads(line)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}:{number} is not a valid record") from error
    return records


# ---------------------------------------------------------------- Verification
def verify_dataset_changes(root: str | Path) -> bool:
    """Require that every change to a Dataset has a record.

    The files must be the output of the last recorded program. Without records,
    they are compared with the published manifest.

    Parameters
    ----------
    root : str or Path
        Dataset root.

    Returns
    -------
    bool
        ``True`` when verified. ``False`` when there is nothing to compare
        with, so the answer is unknown.

    Raises
    ------
    ValueError
        If a file does not match the records or the manifest.
    """
    root = Path(root)
    files, records = hash_dataset_files(root), read_change_records(root)
    if not records:
        return _compare_with_manifest(root, files)
    if compute_dataset_id(files) != records[-1].output_id:
        raise ValueError(
            f"{root} has a change without a record: a file was changed, added, or"
            " removed after the last recorded program"
        )
    return True


# ---------------------------------------------------------------- Helpers
def _is_dataset_content(path: str) -> bool:
    """Return whether a relative path is Dataset content, not bookkeeping."""
    return path not in {CHANGES, MANIFEST}


def _hash_file_contents(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare_with_manifest(root: Path, files: Mapping[str, str]) -> bool:
    """Require the published files; return False when there is no manifest."""
    path = root / MANIFEST
    if not path.is_file():
        return False
    listed = json.loads(path.read_text(encoding="utf-8"))["files"]
    published = {
        name: entry["sha256"]
        for name, entry in listed.items()
        if _is_dataset_content(name)
    }
    different = sorted(
        name
        for name in published.keys() | files.keys()
        if published.get(name) != files.get(name)
    )
    if different:
        raise ValueError(
            f"{len(different)} file(s) differ from {MANIFEST} without a record,"
            f" such as {different[0]}"
        )
    return True


def _find_code_commit() -> str | None:
    """Return the Git commit of the package sources, or None when untracked."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_PACKAGE_ROOT), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()

    try:
        # An installed copy inside another checkout is not tracked there.
        git("ls-files", "--error-unmatch", "__init__.py")
        commit = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--", "*.py")
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}-dirty" if changed else commit
