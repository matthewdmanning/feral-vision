"""Google Cloud API access through Application Default Credentials (ADC).

Use these functions instead of the ``gcloud`` CLI. They need no ``gcloud`` on
``PATH``, return structured responses, and raise ``HttpError`` with the API
status. Tests pass ``http=HttpMockSequence(...)`` to :func:`create_service`.

Every Google client gets its credentials from :func:`default_credentials`.
In a Claude Code cloud session, the session's agent proxy signs Google API
requests and no key reaches the session, so requests go out unauthenticated.
Everywhere else, ADC applies unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

import google.auth
from google.auth.credentials import AnonymousCredentials, Credentials
from googleapiclient.discovery import Resource, build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload, build_http

if TYPE_CHECKING:
    from google.cloud.storage import Client as StorageClient

CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
CLOUD_PLATFORM_READ_ONLY = "https://www.googleapis.com/auth/cloud-platform.read-only"
RETRIES = 3
# Claude Code cloud sessions set this gcloud variable to a placeholder that
# starts with this prefix; the agent proxy holds the real credential.
PROXY_TOKEN_PREFIX = "proxy-"


def proxy_signs_requests() -> bool:
    """Return whether a Claude Code agent proxy signs Google API requests.

    The signal is the placeholder in ``CLOUDSDK_AUTH_ACCESS_TOKEN``. A real
    access token in that variable, or an explicit
    ``GOOGLE_APPLICATION_CREDENTIALS`` file, keeps the normal ADC path.

    Returns
    -------
    bool
        ``True`` inside a Claude Code cloud session with proxy authentication.
    """
    token = os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN", "")
    return token.startswith(PROXY_TOKEN_PREFIX) and not os.environ.get(
        "GOOGLE_APPLICATION_CREDENTIALS"
    )


def default_credentials(
    scopes: Iterable[str] = (CLOUD_PLATFORM,),
    *,
    quota_project_id: str | None = None,
) -> tuple[Credentials, str | None]:
    """Return the credentials and project for Google clients in this process.

    Parameters
    ----------
    scopes
        OAuth scopes for ADC. The proxy path ignores them.
    quota_project_id
        Project billed for quota under ADC. The proxy path ignores it.

    Returns
    -------
    tuple[Credentials, str | None]
        Under the agent proxy: anonymous credentials, so no ``Authorization``
        header leaves the session, and the project from ``PROJECT_ID``.
        Otherwise: the result of ``google.auth.default``.

    Raises
    ------
    KeyError
        Under the agent proxy, if ``PROJECT_ID`` is missing or empty.
    """
    if proxy_signs_requests():
        project = os.environ.get("PROJECT_ID")
        if not project:
            raise KeyError(
                "PROJECT_ID must be set in the cloud environment's variables: "
                "the agent proxy signs requests, but cannot supply a project"
            )
        return AnonymousCredentials(), project
    return google.auth.default(scopes=list(scopes), quota_project_id=quota_project_id)


def create_service(
    api: str,
    version: str,
    *,
    scopes: Iterable[str] = (CLOUD_PLATFORM,),
    quota_project_id: str | None = None,
    http: Any | None = None,
) -> Resource:
    """Build one discovery client from :func:`default_credentials` unless ``http`` is given."""
    if http is not None:
        return build(
            api, version, http=http, cache_discovery=False, static_discovery=False
        )
    credentials, _ = default_credentials(scopes, quota_project_id=quota_project_id)
    if isinstance(credentials, AnonymousCredentials):
        # Plain transport: a 401 then raises HttpError, not a refresh error
        # from anonymous credentials.
        return build(api, version, http=build_http(), cache_discovery=False)
    return build(api, version, credentials=credentials, cache_discovery=False)


def storage_client() -> StorageClient:
    """Return a Cloud Storage client from :func:`default_credentials`.

    Returns
    -------
    google.cloud.storage.Client
        A client for the credentials and project of this process.
    """
    from google.cloud import storage

    credentials, project = default_credentials(storage.Client.SCOPE)
    return storage.Client(project=project, credentials=credentials)


def execute(request: Any) -> Any:
    """Run one API request with the standard retry count."""
    return request.execute(num_retries=RETRIES)


def list_items(collection: Any, method: str, items_key: str, **params: Any) -> list:
    """Return the items of every page of a list method."""
    request = getattr(collection, method)(**params)
    items: list = []
    while request is not None:
        response = execute(request)
        items += response.get(items_key, [])
        request = getattr(collection, f"{method}_next")(request, response)
    return items


# ---------------------------------------------------------------- Cloud Storage


def split_gcs_uri(uri: str) -> tuple[str, str, int | None]:
    """Split ``gs://<bucket>/name[#generation]`` into bucket, object name, generation."""
    parsed = urlsplit(uri)
    if parsed.scheme != "gs" or not parsed.netloc or parsed.query:
        raise ValueError(f"Not a Cloud Storage URI: {uri}")
    generation = int(parsed.fragment) if parsed.fragment else None
    return parsed.netloc, parsed.path.lstrip("/"), generation


def get_object(storage: Resource, uri: str) -> dict[str, Any]:
    """Return object metadata. A ``#generation`` suffix selects that generation."""
    bucket, name, generation = split_gcs_uri(uri)
    params: dict[str, Any] = {"bucket": bucket, "object": name}
    if generation is not None:
        params["generation"] = generation
    return execute(storage.objects().get(**params))


def list_objects(
    storage: Resource,
    prefix_uri: str,
    *,
    max_results: int | None = None,
    match_glob: str | None = None,
) -> list[dict[str, Any]]:
    """List objects under a folder prefix.

    ``max_results`` reads one page only. ``match_glob`` is the Cloud Storage
    ``matchGlob`` filter on full object names, where ``**`` also matches ``/``.
    """
    bucket, name, _ = split_gcs_uri(prefix_uri)
    params: dict[str, Any] = {
        "bucket": bucket,
        "prefix": f"{name.rstrip('/')}/" if name else "",
    }
    if match_glob is not None:
        params["matchGlob"] = match_glob
    objects = storage.objects()
    if max_results is not None:
        response = execute(objects.list(maxResults=max_results, **params))
        return response.get("items", [])
    return list_items(objects, "list", "items", **params)


def download_object(storage: Resource, uri: str, path: Path) -> Path:
    """Download one object (or one ``#generation``) to ``path``."""
    bucket, name, generation = split_gcs_uri(uri)
    params: dict[str, Any] = {"bucket": bucket, "object": name}
    if generation is not None:
        params["generation"] = generation
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        downloader = MediaIoBaseDownload(stream, storage.objects().get_media(**params))
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=RETRIES)
    return path


def download_prefix(storage: Resource, prefix_uri: str, directory: Path) -> list[Path]:
    """Download every object under a folder prefix, keeping relative paths."""
    bucket, name, _ = split_gcs_uri(prefix_uri)
    prefix = f"{name.rstrip('/')}/" if name else ""
    paths = []
    for item in list_objects(storage, prefix_uri):
        relative = item["name"].removeprefix(prefix)
        if not relative or relative.endswith("/"):
            continue  # Folder placeholder objects hold no file.
        paths.append(
            download_object(
                storage, f"gs://{bucket}/{item['name']}", directory / relative
            )
        )
    return paths


def upload_file(storage: Resource, path: Path, uri: str) -> dict[str, Any]:
    """Upload one local file to ``uri`` and return the new object metadata."""
    bucket, name, _ = split_gcs_uri(uri)
    media = MediaFileUpload(str(path), resumable=False)
    return execute(storage.objects().insert(bucket=bucket, name=name, media_body=media))


def delete_object(storage: Resource, uri: str) -> None:
    """Delete one object."""
    bucket, name, _ = split_gcs_uri(uri)
    execute(storage.objects().delete(bucket=bucket, object=name))


# ---------------------------------------------------------------- Artifact Registry


def repository_name(project: str, region: str, repository: str) -> str:
    """Return the Artifact Registry resource name of one repository."""
    return f"projects/{project}/locations/{region}/repositories/{repository}"


def docker_image_name(image_reference: str) -> str:
    """Map ``REGION-docker.pkg.dev/PROJECT/REPO/IMAGE@sha256:D`` to its resource name."""
    host, project, repository, image = image_reference.split("/", 3)
    region = host.removesuffix("-docker.pkg.dev")
    if region == host or "@sha256:" not in image:
        raise ValueError(
            f"Not a digest-pinned Artifact Registry image: {image_reference}"
        )
    return (
        f"{repository_name(project, region, repository)}"
        f"/dockerImages/{quote(image, safe='@:')}"
    )


# ---------------------------------------------------------------- Parameter Manager


def render_parameter(
    project: str,
    parameter: str,
    version: str,
    *,
    location: str = "global",
    http: Any | None = None,
) -> bytes:
    """Return the rendered payload of one Parameter Manager parameter version."""
    import base64

    versions = (
        create_service("parametermanager", "v1", http=http)
        .projects()
        .locations()
        .parameters()
        .versions()
    )
    name = (
        f"projects/{project}/locations/{location}/parameters/{parameter}"
        f"/versions/{version}"
    )
    response = execute(versions.render(name=name))
    return base64.b64decode(response["renderedPayload"], validate=True)


# ---------------------------------------------------------------- Resource Manager


def find_project_id(display_name: str, *, http: Any | None = None) -> str:
    """Return the ID of the one active project with this display name.

    The display name is matched locally, so it is never sent in a request.
    """
    projects = create_service(
        "cloudresourcemanager", "v1", scopes=(CLOUD_PLATFORM_READ_ONLY,), http=http
    ).projects()
    matches = [
        project["projectId"]
        for project in list_items(projects, "list", "projects")
        if project.get("name") == display_name
        and project.get("lifecycleState") == "ACTIVE"
    ]
    if len(matches) != 1:
        raise LookupError(
            f"Expected 1 active project for the display name, found {len(matches)}"
        )
    return matches[0]
