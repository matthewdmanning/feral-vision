"""Submit a Cloud Build from a local source folder with Google's API clients.

The steps: pack the folder's files into a ``.tar.gz``, upload it to Cloud
Storage, create the build from a build config file, and wait for it to end.
The packed files are the ones Git lists: tracked files plus untracked files
that ``.gitignore`` does not exclude, less anything ``.gcloudignore`` excludes,
as ``gcloud builds submit`` did. Uncommitted edits are included.
"""

from __future__ import annotations

import subprocess
import tarfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from googleapiclient.discovery import Resource

from sightkit_learn.google_cloud import execute

# Build states after which the build no longer changes.
TERMINAL_STATUSES = frozenset(
    {"SUCCESS", "FAILURE", "INTERNAL_ERROR", "TIMEOUT", "CANCELLED", "EXPIRED"}
)
POLL_SECONDS = 10.0


def default_source_bucket(project: str) -> str:
    """Return Cloud Build's default source bucket, ``{project}_cloudbuild``."""
    return f"{project}_cloudbuild"


def source_files(root: Path) -> list[str]:
    """List the files to pack, relative to ``root``, in sorted order.

    Tracked files plus untracked files that ``.gitignore`` does not exclude.
    Tracked files deleted from the working tree are left out. When
    ``root/.gcloudignore`` exists, files it excludes are left out too. Its
    ``#!include:.gitignore`` line is a comment to Git, so ``.gitignore`` is
    added with ``--exclude-standard``. Git reads both files with its own
    ignore rules, ``!`` negations included.
    """
    excludes = ["--exclude-standard"]
    if (root / ".gcloudignore").is_file():
        excludes.append("--exclude-from=.gcloudignore")

    def listed(*options: str) -> set[str]:
        output = subprocess.run(
            ["git", "ls-files", "-z", *options],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.decode()
        return {name for name in output.split("\0") if name}

    tracked = listed("--cached") - listed("--cached", "--ignored", *excludes)
    names = tracked | listed("--others", *excludes)
    return sorted(name for name in names if (root / name).is_file())


def write_source_archive(root: Path, files: Sequence[str], archive: Path) -> Path:
    """Write ``files`` (relative to ``root``) into a gzipped tar at ``archive``."""
    with tarfile.open(archive, "w:gz") as tar:
        for name in files:
            tar.add(root / name, arcname=name, recursive=False)
    return archive


def source_object_name(
    *,
    clock: Callable[[], float] = time.time,
    token: Callable[[], str] = lambda: uuid.uuid4().hex,
) -> str:
    """Return a new object name for one source archive: ``source/<time>-<id>.tar.gz``."""
    return f"source/{int(clock())}-{token()}.tar.gz"


def build_request(
    config: Mapping[str, Any],
    *,
    bucket: str,
    source_object: str,
    substitutions: Mapping[str, str] | None = None,
    service_account: str | None = None,
) -> dict[str, Any]:
    """Return the ``Build`` body: the config file plus source, values, and identity.

    Parameters
    ----------
    config
        The parsed build config file (``steps``, ``images``, ``options``...).
    bucket, source_object
        Where the uploaded source archive is.
    substitutions
        Values for ``${_NAME}`` variables. They override the config's own.
    service_account
        Full resource name, ``projects/PROJECT/serviceAccounts/EMAIL``.
    """
    body: dict[str, Any] = dict(config)
    body["source"] = {"storageSource": {"bucket": bucket, "object": source_object}}
    if substitutions:
        body["substitutions"] = {**body.get("substitutions", {}), **substitutions}
    if service_account:
        body["serviceAccount"] = service_account
    return body


def build_name(project: str, region: str, build_id: str) -> str:
    """Return the regional resource name of one build."""
    return f"projects/{project}/locations/{region}/builds/{build_id}"


def create_build(
    cloudbuild: Resource, *, project: str, region: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """Start a build and return the queued ``Build`` from the operation metadata."""
    builds = cloudbuild.projects().locations().builds()
    operation = execute(
        builds.create(
            parent=f"projects/{project}/locations/{region}",
            projectId=project,
            body=dict(body),
        )
    )
    return operation["metadata"]["build"]


def wait_for_build(
    cloudbuild: Resource,
    name: str,
    *,
    poll_seconds: float = POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Poll a build until it ends. ``on_status`` hears each new status once."""
    builds = cloudbuild.projects().locations().builds()
    last = ""
    while True:
        build = execute(builds.get(name=name))
        status = build.get("status", "")
        if status != last and on_status is not None:
            on_status(status)
        last = status
        if status in TERMINAL_STATUSES:
            return build
        sleep(poll_seconds)


def build_log_lines(logging: Resource, project: str, build_id: str) -> list[str]:
    """Return the build's log lines from Cloud Logging, oldest first.

    The config's ``options.logging: CLOUD_LOGGING_ONLY`` sends build logs to
    Cloud Logging only, so they are read back from there after the build ends.
    """
    request: dict[str, Any] = {
        "resourceNames": [f"projects/{project}"],
        "filter": f'resource.type="build" AND resource.labels.build_id="{build_id}"',
        "orderBy": "timestamp asc",
        "pageSize": 1000,
    }
    lines: list[str] = []
    while True:
        response = execute(logging.entries().list(body=request))
        lines.extend(
            entry["textPayload"]
            for entry in response.get("entries", [])
            if "textPayload" in entry
        )
        token = response.get("nextPageToken")
        if not token:
            return lines
        request["pageToken"] = token
