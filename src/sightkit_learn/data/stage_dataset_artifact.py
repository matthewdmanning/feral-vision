"""Stage one published Dataset Artifact from Cloud Storage onto local disk.

The training VM runs this inside the training container, before training::

    python -m sightkit_learn.data.stage_dataset_artifact verify \
        --dataset-uri gs://BUCKET/data/CONFIG/VERSION --manifest-generation N
    python -m sightkit_learn.data.stage_dataset_artifact stage \
        --dataset-uri gs://BUCKET/data/CONFIG/VERSION --manifest-generation N \
        --destination /data/dataset

``stage`` writes every payload file and ``dataset-artifact.json`` under
``--destination``, keeping relative paths. The annotation format does not
matter: COCO JSON, per-image YOLO or VOC files, CSV lists, masks, and class
directories with no annotation file all stage the same way.

The manifest is read at its reviewed generation. It lists the generation and
SHA-256 of every payload file, so it pins the whole Dataset. Files download in
parallel threads; files whose MD5 already matches are skipped.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sightkit_learn.google_cloud import split_gcs_uri, storage_client

if TYPE_CHECKING:
    from google.cloud.storage import Client

MANIFEST = "dataset-artifact.json"
PAYLOAD = "payload"
# Threads suit many small image files. In a timed test, 300 images took
# 3.2 s with 32 threads, 4.2 s with 8, and 19.9 s one at a time.
DOWNLOAD_WORKERS = 32


def _base(dataset_uri: str) -> tuple[str, str]:
    bucket, name, generation = split_gcs_uri(dataset_uri)
    if generation is not None or not name.strip("/"):
        raise ValueError(f"Not a Dataset Artifact folder URI: {dataset_uri}")
    return bucket, name.strip("/")


def _md5_base64(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_files(manifest: Any) -> dict[str, dict[str, Any]]:
    """Return the payload files that a ``dataset-artifact.json`` lists.

    Parameters
    ----------
    manifest : Any
        Parsed manifest.

    Returns
    -------
    dict
        ``{"generation": int, "sha256": str}`` by path below ``payload/``.

    Raises
    ------
    ValueError
        If the manifest lists no files, lists a file without its generation
        and SHA-256, or lists nothing under ``images/``.
    """
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{MANIFEST} lists no payload files")
    for name, record in files.items():
        if not isinstance(record, dict) or not (
            record.get("generation") and record.get("sha256")
        ):
            raise ValueError(f"{MANIFEST} has no generation and sha256 for {name}")
    if not any(name.startswith("images/") for name in files):
        raise ValueError(f"{MANIFEST} lists no images")
    return files


def check_payload(
    files: Mapping[str, Mapping[str, Any]], published: Mapping[str, int]
) -> None:
    """Check that the stored payload is exactly what the manifest lists.

    Parameters
    ----------
    files : Mapping
        Result of :func:`manifest_files`.
    published : Mapping
        Current object generation by path below ``payload/``.

    Raises
    ------
    ValueError
        Naming one missing, replaced, or unlisted file.
    """
    for name, record in files.items():
        if name not in published:
            raise ValueError(f"payload file is missing: {name}")
        if int(record["generation"]) != published[name]:
            raise ValueError(
                f"payload file was replaced: {name} has generation "
                f"{published[name]}, {MANIFEST} lists {record['generation']}"
            )
    unlisted = sorted(set(published) - set(files))
    if unlisted:
        raise ValueError(f"payload file is not in {MANIFEST}: {unlisted[0]}")


def verify_dataset_artifact(
    client: Client, dataset_uri: str, manifest_generation: int
) -> tuple[bytes, dict[str, dict[str, Any]]]:
    """Check the pinned manifest and that the stored payload matches it.

    Returns
    -------
    tuple[bytes, dict]
        The manifest's exact bytes and the files it lists.

    Raises
    ------
    FileNotFoundError
        If the manifest does not exist at ``manifest_generation``.
    ValueError
        If the manifest is malformed or the payload differs from it.
    """
    bucket_name, base = _base(dataset_uri)
    manifest = client.bucket(bucket_name).get_blob(
        f"{base}/{MANIFEST}", generation=manifest_generation
    )
    if manifest is None:
        raise FileNotFoundError(
            f"missing gs://{bucket_name}/{base}/{MANIFEST}#{manifest_generation}"
        )
    content = manifest.download_as_bytes()
    files = manifest_files(json.loads(content))
    prefix = f"{base}/{PAYLOAD}/"
    check_payload(
        files,
        {
            blob.name.removeprefix(prefix): blob.generation
            for blob in client.list_blobs(bucket_name, prefix=prefix)
            if not blob.name.endswith("/")  # Folder placeholders hold no file.
        },
    )
    return content, files


def sync_prefix(
    client: Client,
    prefix_uri: str,
    directory: Path,
    *,
    workers: int = DOWNLOAD_WORKERS,
) -> tuple[int, int]:
    """Download every object under a folder that is missing or changed locally.

    A local file counts as current when its MD5 matches the object's. Objects
    without an MD5 (composite objects) always download. The client checks each
    download's checksum.

    Returns
    -------
    tuple[int, int]
        The number of files downloaded and the number skipped.

    Raises
    ------
    ValueError
        If an object name would write outside ``directory``.
    """
    from google.cloud.storage import transfer_manager

    bucket_name, name, _ = split_gcs_uri(prefix_uri)
    prefix = f"{name.rstrip('/')}/"
    root = directory.resolve()
    pending: list[str] = []
    skipped = 0
    for blob in client.list_blobs(bucket_name, prefix=prefix):
        relative = blob.name.removeprefix(prefix)
        if not relative or relative.endswith("/"):
            continue  # Folder placeholder objects hold no file.
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"object name leaves the destination: {blob.name}")
        if path.is_file() and blob.md5_hash and _md5_base64(path) == blob.md5_hash:
            skipped += 1
            continue
        pending.append(relative)
    if pending:
        transfer_manager.download_many_to_path(
            client.bucket(bucket_name),
            pending,
            destination_directory=str(root),
            blob_name_prefix=prefix,
            worker_type=transfer_manager.THREAD,
            max_workers=workers,
            raise_exception=True,
        )
    return len(pending), skipped


def stage_dataset_artifact(
    client: Client,
    dataset_uri: str,
    manifest_generation: int,
    destination: Path,
) -> tuple[int, int]:
    """Copy the whole payload and its pinned manifest to ``destination``.

    Returns
    -------
    tuple[int, int]
        Files downloaded and files skipped as already current.

    Raises
    ------
    FileNotFoundError
        If the manifest does not exist at ``manifest_generation``.
    ValueError
        If the stored payload or a staged file differs from the manifest.
    """
    content, files = verify_dataset_artifact(client, dataset_uri, manifest_generation)
    bucket_name, base = _base(dataset_uri)
    counts = sync_prefix(client, f"gs://{bucket_name}/{base}/{PAYLOAD}", destination)
    (destination / MANIFEST).write_bytes(content)
    names = list(files)
    with ThreadPoolExecutor() as pool:
        digests = pool.map(_sha256, (destination / name for name in names))
        for name, digest in zip(names, digests, strict=True):
            if digest != files[name]["sha256"]:
                raise ValueError(f"staged file does not match {MANIFEST}: {name}")
    return counts


def _report(status: str, message: str) -> None:
    print(f"[stage-dataset] {status:<6} {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``verify`` or ``stage``. Exit 0 on success, 1 on failure, 2 on bad arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("verify", "stage"))
    parser.add_argument("--dataset-uri", required=True)
    parser.add_argument("--manifest-generation", required=True, type=int)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args(argv)
    if args.command == "stage" and args.destination is None:
        parser.error("stage requires --destination")
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.exceptions import GoogleAuthError

    # Expected failures: a bad URI or object name, a missing object, a payload
    # that differs from the manifest, a local disk error, and Cloud Storage or
    # credential errors. Anything else is a bug and keeps its traceback.
    expected = (ValueError, OSError, GoogleAPIError, GoogleAuthError)
    try:
        client = storage_client()
        if args.command == "verify":
            verify_dataset_artifact(client, args.dataset_uri, args.manifest_generation)
            _report("PASS", f"verified {args.dataset_uri}")
        else:
            downloaded, skipped = stage_dataset_artifact(
                client, args.dataset_uri, args.manifest_generation, args.destination
            )
            _report("PASS", f"staged files downloaded={downloaded} skipped={skipped}")
    except expected as error:
        _report("FAIL", f"{args.command}: {type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
