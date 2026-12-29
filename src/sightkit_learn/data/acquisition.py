"""Acquire a Dataset from published source files: the general Data workflow.

An acquisition configuration names each source file by URI and pinned MD5,
plus a converter that writes the canonical ``images/`` + ``annotations/``
layout. The steps are the same for every source:

1. fetch each source (``gs://``, ``https://``/``http://``, ``file://`` or a
   local path) and verify its checksum;
2. unpack archives (tar in any compression, zip, single-file gzip) with path
   containment checks, since downloaded archives are untrusted;
3. run the configured converter into a staged ``payload/``;
4. write ``dataset-input.json`` and move the staged workspace into place.

The provenance record is written last, so its presence marks a complete
workspace and a later run is a no-op. A dry run reports the plan and touches
neither the network nor the file system.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from urllib.parse import urlsplit

from sightkit_learn.config.requirements import CONVERTIBLE_IMAGE_SUFFIXES
from sightkit_learn.utils import get_logger

logger = get_logger(__name__)

PAYLOAD_DIRNAME = "payload"
INPUT_RECORD_NAME = "dataset-input.json"
# The built-in loader cannot read all of these: data.image_conversion converts them.
IMAGE_SUFFIXES = CONVERTIBLE_IMAGE_SUFFIXES | {".jpg", ".jpeg", ".png", ".webp"}
_CHUNK_BYTES = 1 << 20

Opener = Callable[..., BinaryIO]
Converter = Callable[[Mapping[str, Path], Path], dict[str, Any]]


# ---------------------------------------------------------------- Fetching
def source_scheme(uri: str) -> str:
    """Return how a source URI is fetched: ``gs``, ``http``, or ``file``.

    Raises
    ------
    ValueError
        If the scheme is not supported.
    """
    scheme = urlsplit(uri).scheme
    if scheme in {"http", "https"}:
        return "http"
    if scheme in {"gs", "file"}:
        return scheme
    if scheme == "" or len(scheme) == 1:  # a plain path, including C:\ on Windows
        return "file"
    raise ValueError(f"Unsupported source URI scheme {scheme!r}: {uri}")


def source_file_name(uri: str) -> str:
    """Return the final path component of a source URI."""
    name = PurePosixPath(urlsplit(uri).path).name
    if not name:
        raise ValueError(f"Source URI names no file: {uri}")
    return name


def file_md5(path: Path) -> str:
    """Return the lowercase hex MD5 digest of a file."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_source(
    uri: str,
    destination: Path,
    *,
    timeout: float,
    opener: Opener = urllib.request.urlopen,
    storage: Any | None = None,
) -> Path:
    """Copy one source file to ``destination`` without interpreting it.

    Parameters
    ----------
    uri : str
        ``gs://bucket/object``, an HTTP(S) URL, a ``file://`` URL, or a path.
    destination : Path
        File to create.
    timeout : float
        Socket timeout in seconds for HTTP(S).
    opener : callable, optional
        URL opener returning a context-managed binary stream.
    storage : googleapiclient Resource, optional
        Cloud Storage JSON API client; built from
        :func:`sightkit_learn.google_cloud.create_service` when omitted.

    Returns
    -------
    Path
        The fetched file.
    """
    scheme = source_scheme(uri)
    if scheme == "gs":
        from sightkit_learn.google_cloud import create_service, download_object

        return download_object(
            storage or create_service("storage", "v1"), uri, destination
        )
    if scheme == "http":
        with opener(uri, timeout=timeout) as response, destination.open("wb") as out:
            shutil.copyfileobj(response, out, _CHUNK_BYTES)
        return destination
    parsed = urlsplit(uri)
    local = (
        Path(urllib.request.url2pathname(parsed.path))
        if parsed.scheme == "file"
        else Path(uri)
    )
    shutil.copyfile(local, destination)
    return destination


def verify_md5(path: Path, expected: str) -> None:
    """Raise ``ValueError`` unless ``path`` has the expected MD5 digest."""
    actual = file_md5(path)
    if actual != expected.lower():
        raise ValueError(
            f"Checksum mismatch for {path.name}: expected {expected}, got {actual}"
        )


# --------------------------------------------------------------- Unpacking
def _contained(member: str, destination: Path) -> Path:
    """Resolve an archive member under ``destination`` or raise."""
    if PurePosixPath(member).is_absolute() or ".." in PurePosixPath(member).parts:
        raise ValueError(f"Archive member escapes destination: {member}")
    target = (destination / member).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError(f"Archive member escapes destination: {member}")
    return target


def _extract_zip(archive: Path, destination: Path) -> None:
    """Extract regular files and directories from a zip, rejecting links and escapes."""
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Archive member is a link: {info.filename}")
            target = _contained(info.filename, destination)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out, _CHUNK_BYTES)


def unpack_source(path: Path, destination: Path) -> Path:
    """Unpack an archive into ``destination``; place any other file there as is.

    Tar archives in any compression use the standard library's ``data``
    filter, which rejects absolute paths, parent traversal, escaping links and
    special files. Zip archives get the equivalent checks. A gzip file that is
    not a tar archive is decompressed to one file without its ``.gz`` suffix.

    Parameters
    ----------
    path : Path
        Fetched source file.
    destination : Path
        Directory to create.

    Returns
    -------
    Path
        ``destination``, holding the source's contents.
    """
    destination.mkdir(parents=True)
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as bundle:
            bundle.extractall(destination, filter="data")
    elif zipfile.is_zipfile(path):
        _extract_zip(path, destination)
    elif path.suffix == ".gz":
        with (
            gzip.open(path, "rb") as source,
            (destination / path.stem).open("wb") as out,
        ):
            shutil.copyfileobj(source, out, _CHUNK_BYTES)
    else:
        shutil.copyfile(path, destination / path.name)
    return destination


# -------------------------------------------------------------- Converters
def _class_directory(label: str, pad: int) -> str:
    """Name a class directory, zero-padding integer labels for ordered listing."""
    if label.isdigit():
        return f"{int(label):0{pad}d}"
    if label in {"", ".", ".."} or PurePosixPath(label).name != label or "\\" in label:
        raise ValueError(f"Label is not a valid directory name: {label!r}")
    return label


def read_label_list(
    path: Path, *, label_column: int, file_column: int, has_header: bool
) -> list[tuple[str, str]]:
    """Read ``(label, file_name)`` rows from a CSV label list.

    Raises
    ------
    ValueError
        If a row is short, names a path instead of a file, repeats a file, or
        the list is empty.
    """
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if has_header:
            next(reader, None)
        for line_number, row in enumerate(reader, start=2 if has_header else 1):
            if not row:
                continue
            if len(row) <= max(label_column, file_column):
                raise ValueError(f"{path.name}:{line_number}: too few columns")
            label, file_name = row[label_column].strip(), row[file_column].strip()
            if (
                file_name in {"", ".", ".."}
                or PurePosixPath(file_name).name != file_name
            ):
                raise ValueError(f"{path.name}:{line_number}: not a plain file name")
            if file_name in seen:
                raise ValueError(
                    f"{path.name}:{line_number}: repeated file {file_name}"
                )
            seen.add(file_name)
            rows.append((label, file_name))
    if not rows:
        raise ValueError(f"Label list is empty: {path.name}")
    return rows


def _index_images(root: Path) -> dict[str, Path]:
    """Map each image file name under ``root`` to its unique path."""
    index: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.name in index:
                raise ValueError(f"Image file name occurs twice: {path.name}")
            index[path.name] = path
    return index


def class_directories(
    sources: Mapping[str, Path],
    payload: Path,
    *,
    images: str,
    labels: str,
    label_list: str,
    label_column: int = 0,
    file_column: int = 1,
    has_header: bool = False,
    pad: int = 3,
) -> dict[str, Any]:
    """Convert an image source and a CSV label list into class directories.

    Writes ``payload/images/<class>/<file>`` for each listed image, the layout
    ``torchvision.datasets.ImageFolder`` reads, and copies every file of the
    label source into ``payload/annotations/``. Images missing from the list
    are left out and counted.

    Parameters
    ----------
    sources : Mapping[str, Path]
        Unpacked directory per source name.
    payload : Path
        Dataset root to create.
    images, labels : str
        Source names holding the images and the label list.
    label_list : str
        Relative path of the CSV inside the label source.
    label_column, file_column : int, optional
        Zero-based CSV columns of the label and the image file name.
    has_header : bool, optional
        Whether the CSV starts with a header row.
    pad : int, optional
        Digits for zero-padding integer labels, so alphabetical class order
        equals numeric order.

    Returns
    -------
    dict
        Counts of classes and of listed and unlisted images.

    Raises
    ------
    FileNotFoundError
        If the label list or a listed image is missing.
    """
    list_path = sources[labels] / label_list
    if not list_path.is_file():
        raise FileNotFoundError(
            f"Label list not found in source {labels!r}: {label_list}"
        )
    rows = read_label_list(
        list_path,
        label_column=label_column,
        file_column=file_column,
        has_header=has_header,
    )
    available = _index_images(sources[images])
    missing = sorted(name for _, name in rows if name not in available)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} listed images are absent from source {images!r}, "
            f"for example {missing[0]}"
        )

    for label, file_name in rows:
        target = payload / "images" / _class_directory(label, pad) / file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(available[file_name], target)

    annotations = payload / "annotations"
    annotations.mkdir(parents=True)
    for source in sorted(path for path in sources[labels].rglob("*") if path.is_file()):
        target = annotations / source.relative_to(sources[labels])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    per_class = Counter(label for label, _ in rows)
    return {
        "classes": len(per_class),
        "listed_images": len(rows),
        "unlisted_images_excluded": len(available) - len(rows),
        "min_images_per_class": min(per_class.values()),
        "max_images_per_class": max(per_class.values()),
    }


# ---------------------------------------------------------------- Workflow
def workspace_is_complete(workspace: Path) -> bool:
    """Report whether an earlier acquisition finished in ``workspace``."""
    return (workspace / INPUT_RECORD_NAME).is_file() and (
        workspace / PAYLOAD_DIRNAME / "images"
    ).is_dir()


def acquisition_plan(
    *,
    name: str,
    sources: Mapping[str, Mapping[str, Any]],
    workspace: Path,
) -> dict[str, Any]:
    """Describe what an acquisition would do, reading nothing remote.

    Returns
    -------
    dict
        The workspace state and, per source, its URI, fetch method, pinned
        checksum and fetched file name.
    """
    if workspace_is_complete(workspace):
        state = "complete"
    elif workspace.exists():
        state = "blocked"
    else:
        state = "absent"
    return {
        "dataset": name,
        "workspace": str(workspace),
        "workspace_state": state,
        "sources": {
            key: {
                "uri": source["uri"],
                "fetch": source_scheme(source["uri"]),
                "md5": source["md5"],
                "file": source_file_name(source["uri"]),
            }
            for key, source in sources.items()
        },
    }


def acquire(
    *,
    name: str,
    license: str,
    sources: Mapping[str, Mapping[str, Any]],
    converter: Converter,
    workspace: Path,
    timeout: float,
    opener: Opener = urllib.request.urlopen,
    storage: Any | None = None,
) -> Path:
    """Run the Data workflow once, doing nothing when the Dataset is present.

    Parameters
    ----------
    name, license : str
        Dataset name and source license, recorded as provenance.
    sources : Mapping[str, Mapping[str, Any]]
        Source name to ``{"uri": ..., "md5": ...}``.
    converter : callable
        ``converter(unpacked_sources, payload) -> counts`` writing the Dataset.
    workspace : Path
        Receives ``payload/`` and ``dataset-input.json``.
    timeout : float
        HTTP(S) socket timeout in seconds.
    opener : callable, optional
        URL opener for HTTP(S) sources.
    storage : googleapiclient Resource, optional
        Cloud Storage client for ``gs://`` sources.

    Returns
    -------
    Path
        The Dataset root, ``workspace / "payload"``.

    Raises
    ------
    FileExistsError
        If ``workspace`` exists without a completed acquisition.
    """
    payload = workspace / PAYLOAD_DIRNAME
    if workspace_is_complete(workspace):
        logger.info("Dataset already present at %s; nothing to fetch", payload)
        return payload
    if workspace.exists():
        raise FileExistsError(
            f"Refusing to overwrite an incomplete workspace: {workspace}"
        )
    if not sources:
        raise ValueError("Acquisition needs at least one source")

    workspace.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workspace.parent, prefix=".acquire-") as tmp:
        scratch = Path(tmp)
        unpacked: dict[str, Path] = {}
        for key, source in sources.items():
            logger.info("Fetching source %s from %s", key, source["uri"])
            fetched = scratch / "fetched" / key / source_file_name(source["uri"])
            fetched.parent.mkdir(parents=True)
            fetch_source(
                source["uri"], fetched, timeout=timeout, opener=opener, storage=storage
            )
            verify_md5(fetched, source["md5"])
            unpacked[key] = unpack_source(fetched, scratch / "unpacked" / key)
            fetched.unlink()

        staged = scratch / "workspace"
        counts = converter(unpacked, staged / PAYLOAD_DIRNAME)
        record = {
            "dataset": name,
            "license": license,
            "source": {
                key: {"uri": source["uri"], "md5": source["md5"].lower()}
                for key, source in sources.items()
            },
            "provenance": counts,
        }
        (staged / INPUT_RECORD_NAME).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staged, workspace)
    logger.info("Wrote Dataset %s to %s", name, payload)
    return payload
