"""Record every change to the images of a Dataset, and check the records.

A deterministic program needs one record of how to repeat it. Any other change,
such as a manual edit, needs a record of the exact edit for each file::

    python -m sightkit_learn.data.image_changes record ROOT images/a.jpg EDITED.jpg
    python -m sightkit_learn.data.image_changes check ROOT

``record`` keeps the original under ``ROOT/originals/``, puts the edited file in
its place, and adds a line to ``ROOT/image-changes.jsonl``. If the image has
annotations, also pass ``--annotation EDITED`` or ``--annotation-unchanged``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any

CHANGES = "image-changes.jsonl"
ORIGINALS = "originals"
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
class OriginRecord:
    """The Dataset before its first recorded edit.

    Parameters
    ----------
    dataset_id : str
        Result of :func:`dataset_id`.
    """

    dataset_id: str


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


@dataclass(frozen=True)
class EditRecord:
    """The exact edit of one file: its original and its result.

    Parameters
    ----------
    path : str
        Edited image or annotation file, relative to the Dataset root.
    input_sha256, output_sha256 : str
        File hash before and after the edit.
    original : str
        Kept original, relative to the Dataset root.
    steps : list[dict[str, Any]]
        Exact steps, when the editing tool exports them.
    """

    path: str
    input_sha256: str
    output_sha256: str
    original: str
    steps: list[dict[str, Any]]


Change = OriginRecord | ProgramRecord | EditRecord
_KINDS: dict[str, type[OriginRecord] | type[ProgramRecord] | type[EditRecord]] = {
    "origin": OriginRecord,
    "program": ProgramRecord,
    "edit": EditRecord,
}


# ---------------------------------------------------------------- Identity
def image_seed(seed: int, path: str) -> int:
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


def hash_files(root: str | Path) -> dict[str, str]:
    """Hash every data file of a Dataset.

    Parameters
    ----------
    root : str or Path
        Dataset root. Linked folders are followed.

    Returns
    -------
    dict[str, str]
        SHA-256 of each file, by path relative to ``root``. The change records,
        kept originals, and published manifest are left out.
    """
    root = Path(root)
    files = {
        path.relative_to(root).as_posix(): path
        for folder, _, names in os.walk(root, followlinks=True)
        for path in (Path(folder, name) for name in names)
    }
    names = sorted(name for name in files if _is_data(name))
    with ThreadPoolExecutor() as pool:
        return dict(zip(names, pool.map(_sha256, (files[name] for name in names))))


def dataset_id(files: Mapping[str, str]) -> str:
    """Return one ID for the contents of a Dataset.

    Parameters
    ----------
    files : Mapping[str, str]
        SHA-256 of each file by relative path, from :func:`hash_files` or from
        a published manifest.

    Returns
    -------
    str
        SHA-256 over the sorted paths and hashes.
    """
    lines = (f"{path}\t{files[path]}\n" for path in sorted(files) if _is_data(path))
    return hashlib.sha256("".join(lines).encode()).hexdigest()


# ---------------------------------------------------------------- Records
def program_record(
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
        path.relative_to(_PACKAGE_ROOT).as_posix(): _sha256(path)
        for path in _PACKAGE_ROOT.rglob("*.py")
    }
    return ProgramRecord(
        operation=operation,
        settings=dict(settings),
        packages=versions,
        code_sha256=dataset_id(sources),
        code_commit=_code_commit(),
        input_id=input_id,
        output_id=output_id,
    )


def append_change(root: str | Path, change: Change) -> None:
    """Add one record to a Dataset. Earlier records are never rewritten.

    Parameters
    ----------
    root : str or Path
        Dataset root.
    change : OriginRecord, ProgramRecord, or EditRecord
        Record to add.

    Raises
    ------
    ValueError
        If an edit comes first, an origin does not, or a value is not JSON.
    """
    path = Path(root) / CHANGES
    first = not path.is_file() or path.stat().st_size == 0
    if first and isinstance(change, EditRecord):
        raise ValueError(f"{path} must start with an origin or a program record")
    if not first and isinstance(change, OriginRecord):
        raise ValueError(f"{path} already has records; an origin must come first")
    kind = next(name for name, record in _KINDS.items() if isinstance(change, record))
    try:
        line = json.dumps(
            {"kind": kind, **asdict(change)}, ensure_ascii=False, allow_nan=False
        )
    except TypeError as error:
        raise ValueError(f"record values must be JSON types: {error}") from error
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def read_changes(root: str | Path) -> list[Change]:
    """Read the change records of a Dataset, oldest first.

    Parameters
    ----------
    root : str or Path
        Dataset root.

    Returns
    -------
    list[OriginRecord | ProgramRecord | EditRecord]
        Empty when the Dataset has no records.

    Raises
    ------
    ValueError
        If a line is not a valid record.
    """
    path = Path(root) / CHANGES
    if not path.is_file():
        return []
    changes: list[Change] = []
    lines = path.read_text(encoding="utf-8").split("\n")
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            fields = json.loads(line)
            changes.append(_KINDS[fields.pop("kind")](**fields))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{number} is not a valid record") from error
    return changes


# ---------------------------------------------------------------- Edits
def record_edit(
    root: str | Path,
    path: str,
    edited: str | Path,
    steps: Sequence[Mapping[str, Any]] = (),
) -> EditRecord:
    """Replace one Dataset file with its edited version, and record the edit.

    The original is kept under ``originals/``. Together with the edited file it
    is the exact edit.

    Parameters
    ----------
    root : str or Path
        Dataset root.
    path : str
        File to replace, relative to ``root``: an image or an annotation file.
    edited : str or Path
        Edited file, with the same suffix.
    steps : Sequence[Mapping[str, Any]], optional
        Exact steps, when the editing tool exports them.

    Returns
    -------
    EditRecord
        The added record.

    Raises
    ------
    FileNotFoundError
        If either file is missing.
    ValueError
        If the path is outside ``images/`` and ``annotations/``, the file type
        or content does not fit, or the file has an unrecorded change.
    """
    root, edited = Path(root), Path(edited)
    name, before, after = _check_edit(root, path, edited)
    target = root / name
    try:
        exact_steps = [dict(step) for step in steps]
        json.dumps(exact_steps, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"steps must be a list of JSON objects: {error}") from error

    changes = read_changes(root)
    last = next(
        (
            change
            for change in reversed(changes)
            if isinstance(change, ProgramRecord)
            or (isinstance(change, EditRecord) and change.path == name)
        ),
        None,
    )
    if isinstance(last, EditRecord) and last.output_sha256 != before:
        raise ValueError(f"{name} has a change without a record")

    if not changes:
        files = hash_files(root)
        _compare_with_manifest(root, files)
        append_change(root, OriginRecord(dataset_id(files)))
    original = PurePosixPath(ORIGINALS, f"{before}{target.suffix.lower()}")
    _copy(target, root / original)
    _copy(edited, target)
    record = EditRecord(name, before, after, original.as_posix(), exact_steps)
    append_change(root, record)
    return record


def check_changes(root: str | Path) -> bool:
    """Check that every change to a Dataset has a record.

    Edits are undone by hash, newest first. The result must be the output of
    the last program, or the origin when no program ran. Without records, the
    files are compared with the published manifest.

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
    files, changes = hash_files(root), read_changes(root)
    if not changes:
        return _compare_with_manifest(root, files)

    for change in reversed(changes):
        if not isinstance(change, EditRecord):
            expected = (
                change.output_id
                if isinstance(change, ProgramRecord)
                else change.dataset_id
            )
            if dataset_id(files) != expected:
                raise ValueError(
                    f"{root} has a change without a record: apart from its recorded"
                    " edits, a file was changed, added, or removed"
                )
            return True
        if files.get(change.path) != change.output_sha256:
            raise ValueError(f"{change.path} has a change without a record")
        original = root / change.original
        if not original.is_file() or _sha256(original) != change.input_sha256:
            raise ValueError(f"{change.original} is not the original of {change.path}")
        files[change.path] = change.input_sha256
    raise ValueError(f"{root / CHANGES} must start with an origin or a program record")


# ---------------------------------------------------------------- Helpers
def _check_edit(root: Path, path: str, edited: Path) -> tuple[str, str, str]:
    """Return the normalized path and both hashes of an edit that can be recorded."""
    relative = PurePosixPath(path)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[:1] not in {("images",), ("annotations",)}
    ):
        raise ValueError(f"path must be inside images/ or annotations/: {path}")
    if edited.suffix.lower() != relative.suffix.lower():
        raise ValueError(f"{edited} must have the same file type as {path}")
    before, after = _sha256(root / relative), _sha256(edited)
    if before == after:
        raise ValueError(f"{edited} has the same content as {path}")
    return relative.as_posix(), before, after


def _is_data(path: str) -> bool:
    """Return whether a relative path is Dataset content, not bookkeeping."""
    return path not in {CHANGES, MANIFEST} and not path.startswith(f"{ORIGINALS}/")


def _sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _copy(source: Path, destination: Path) -> None:
    """Copy a file so that the destination is never half written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".image-changes-", dir=destination.parent
    ) as temporary:
        partial = Path(temporary) / destination.name
        shutil.copyfile(source, partial)
        os.replace(partial, destination)


def _compare_with_manifest(root: Path, files: Mapping[str, str]) -> bool:
    """Require the published files; return False when there is no manifest."""
    path = root / MANIFEST
    if not path.is_file():
        return False
    listed = json.loads(path.read_text(encoding="utf-8"))["files"]
    published = {
        name: entry["sha256"] for name, entry in listed.items() if _is_data(name)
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


def _code_commit() -> str | None:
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


def _annotation_files(root: Path, image: str) -> list[str]:
    """Return the annotation files that can describe an image."""
    relative = PurePosixPath(image).relative_to("images")
    folder = root / "annotations" / relative.parent
    names: Iterable[Path] = folder.iterdir() if folder.is_dir() else ()
    found = [path for path in names if path.is_file() and path.stem == relative.stem]
    shared = root / "annotations" / "instances.json"
    if shared.is_file() and shared not in found:
        found.append(shared)
    return sorted(path.relative_to(root).as_posix() for path in found)


def main(argv: Sequence[str] | None = None) -> int:
    """Record or check image changes. Exit 0 on success and 1 on failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="replace an image and record the edit")
    record.add_argument("root", type=Path)
    record.add_argument("image", help="image path relative to ROOT, in images/")
    record.add_argument("edited", type=Path)
    record.add_argument("--steps", type=Path, help="JSON list of exact edit steps")
    labels = record.add_mutually_exclusive_group()
    labels.add_argument("--annotation", type=Path, help="edited annotation file")
    labels.add_argument("--annotation-unchanged", action="store_true")
    check = commands.add_parser("check", help="find changes without a record")
    check.add_argument("root", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            verified = check_changes(args.root)
            print(
                "verified: every change has a record"
                if verified
                else f"unknown: no records and no {MANIFEST} to compare with"
            )
            return 0
        _record_command(args)
    except (OSError, ValueError) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    return 0


def _record_command(args: argparse.Namespace) -> None:
    """Record an edited image and, when given, its edited annotation file."""
    if PurePosixPath(args.image).parts[:1] != ("images",):
        raise ValueError(f"image must be inside images/: {args.image}")
    annotations = _annotation_files(args.root, args.image)
    edits = [(args.image, args.edited)]
    if args.annotation is not None:
        suffix = args.annotation.suffix.lower()
        matches = [
            name for name in annotations if PurePosixPath(name).suffix.lower() == suffix
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{args.annotation} must match one annotation file: {annotations}"
            )
        edits.append((matches[0], args.annotation))
    elif annotations and not args.annotation_unchanged:
        raise ValueError(
            f"{args.image} has annotations: {', '.join(annotations)}. Pass"
            " --annotation with the edited file, or --annotation-unchanged"
        )
    for path, edited in edits:
        _check_edit(args.root, path, edited)  # Fail before any file changes.
    steps = json.loads(args.steps.read_text(encoding="utf-8")) if args.steps else []
    for path, edited in edits:
        change = record_edit(
            args.root, path, edited, steps if path == args.image else ()
        )
        print(f"recorded {change.path}; original kept in {change.original}")


if __name__ == "__main__":
    raise SystemExit(main())
