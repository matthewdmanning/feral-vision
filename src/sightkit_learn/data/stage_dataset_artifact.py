"""Stage one published Dataset Artifact from Cloud Storage onto local disk.

The training VM runs this inside the training container, before training::

    python -m sightkit_learn.data.stage_dataset_artifact verify \
        --dataset-uri gs://BUCKET/data/CONFIG/VERSION --annotation-generation N
    python -m sightkit_learn.data.stage_dataset_artifact stage \
        --dataset-uri gs://BUCKET/data/CONFIG/VERSION --annotation-generation N \
        --destination /data/dataset

``stage`` writes ``images/``, ``annotations/instances.json``, and
``dataset-artifact.json`` under ``--destination``. Images download in parallel
threads; files whose MD5 already matches are skipped. The annotation file is
read at the reviewed generation, so a replaced object cannot change the input.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sightkit_learn.google_cloud import split_gcs_uri, storage_client

if TYPE_CHECKING:
    from google.cloud.storage import Client

MANIFEST = "dataset-artifact.json"
IMAGES = "payload/images"
ANNOTATION = "payload/annotations/instances.json"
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


def verify_dataset_artifact(
    client: Client, dataset_uri: str, annotation_generation: int
) -> None:
    """Check that the images, the manifest, and the pinned annotation exist.

    Raises
    ------
    FileNotFoundError
        Naming the first missing part.
    """
    bucket_name, base = _base(dataset_uri)
    bucket = client.bucket(bucket_name)
    images = f"{base}/{IMAGES}/"
    if not any(
        True for _ in client.list_blobs(bucket_name, prefix=images, max_results=1)
    ):
        raise FileNotFoundError(f"no images under gs://{bucket_name}/{images}")
    if bucket.get_blob(f"{base}/{MANIFEST}") is None:
        raise FileNotFoundError(f"missing gs://{bucket_name}/{base}/{MANIFEST}")
    annotation = f"{base}/{ANNOTATION}"
    if bucket.get_blob(annotation, generation=annotation_generation) is None:
        raise FileNotFoundError(
            f"missing gs://{bucket_name}/{annotation}#{annotation_generation}"
        )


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
    annotation_generation: int,
    destination: Path,
) -> tuple[int, int]:
    """Copy the images, the pinned annotation, and the manifest to ``destination``.

    Returns
    -------
    tuple[int, int]
        Images downloaded and images skipped as already current.
    """
    bucket_name, base = _base(dataset_uri)
    bucket = client.bucket(bucket_name)
    counts = sync_prefix(
        client, f"gs://{bucket_name}/{base}/{IMAGES}", destination / "images"
    )
    annotation_path = destination / "annotations" / "instances.json"
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    bucket.blob(
        f"{base}/{ANNOTATION}", generation=annotation_generation
    ).download_to_filename(str(annotation_path))
    bucket.blob(f"{base}/{MANIFEST}").download_to_filename(str(destination / MANIFEST))
    return counts


def _report(status: str, message: str) -> None:
    print(f"[stage-dataset] {status:<6} {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``verify`` or ``stage``. Exit 0 on success, 1 on failure, 2 on bad arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("verify", "stage"))
    parser.add_argument("--dataset-uri", required=True)
    parser.add_argument("--annotation-generation", required=True, type=int)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args(argv)
    if args.command == "stage" and args.destination is None:
        parser.error("stage requires --destination")
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.exceptions import GoogleAuthError

    # Expected failures: a bad URI or object name, a missing object, a local
    # disk error, and Cloud Storage or credential errors. Anything else is a
    # bug and keeps its traceback.
    expected = (ValueError, OSError, GoogleAPIError, GoogleAuthError)
    try:
        client = storage_client()
        if args.command == "verify":
            verify_dataset_artifact(
                client, args.dataset_uri, args.annotation_generation
            )
            _report("PASS", f"verified {args.dataset_uri}")
        else:
            downloaded, skipped = stage_dataset_artifact(
                client, args.dataset_uri, args.annotation_generation, args.destination
            )
            _report("PASS", f"staged images downloaded={downloaded} skipped={skipped}")
    except expected as error:
        _report("FAIL", f"{args.command}: {type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
