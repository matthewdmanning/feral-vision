"""Google Cloud API helpers that replace gcloud CLI calls."""

from __future__ import annotations

import json
from pathlib import Path

import googleapiclient.discovery_cache
import pytest
from google.auth.credentials import AnonymousCredentials
from google.oauth2.credentials import Credentials as UserCredentials
from googleapiclient.http import HttpMockSequence

from sightkit_learn import google_cloud
from sightkit_learn.google_cloud import (
    create_service,
    default_credentials,
    docker_image_name,
    download_prefix,
    find_project_id,
    get_object,
    list_objects,
    split_gcs_uri,
    storage_client,
    upload_file,
)

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


class RecordingHttp(HttpMockSequence):
    """Google's HTTP response sequence with a record of outgoing requests."""

    def __init__(self, responses: list[tuple[dict[str, str], str | bytes]]) -> None:
        super().__init__(responses)
        self.requests: list[tuple[str, str]] = []

    def request(self, uri, method="GET", body=None, headers=None, **kwargs):
        self.requests.append((uri, method))
        return super().request(uri, method=method, body=body, headers=headers, **kwargs)


def discovery(api: str, version: str) -> str:
    """Read a discovery document packaged with Google's client."""
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    return (documents / f"{api}.{version}.json").read_text()


def ok(body: object) -> tuple[dict[str, str], str]:
    return {"status": "200"}, body if isinstance(body, str) else json.dumps(body)


def storage_service(*responses: tuple[dict[str, str], str | bytes]):
    http = RecordingHttp([ok(discovery("storage", "v1")), *responses])
    return create_service("storage", "v1", http=http), http


def project(project_id: str, name: str, state: str = "ACTIVE") -> dict[str, str]:
    return {"projectId": project_id, "name": name, "lifecycleState": state}


def crm_http(*pages: dict[str, object]) -> HttpMockSequence:
    return HttpMockSequence(
        [ok(discovery("cloudresourcemanager", "v1")), *(ok(page) for page in pages)]
    )


# ---------------------------------------------------------------------------
# Resource names
# ---------------------------------------------------------------------------


def test_split_gcs_uri_reads_bucket_object_and_generation() -> None:
    assert split_gcs_uri("gs://b/a/b.json#12") == ("b", "a/b.json", 12)
    assert split_gcs_uri("gs://b") == ("b", "", None)


def test_split_gcs_uri_rejects_other_schemes() -> None:
    with pytest.raises(ValueError, match="Not a Cloud Storage URI"):
        split_gcs_uri("s3://b/a")


def test_docker_image_name_maps_digest_reference() -> None:
    digest = "sha256:" + "a" * 64
    assert docker_image_name(f"us-east4-docker.pkg.dev/p/repo/trainer@{digest}") == (
        f"projects/p/locations/us-east4/repositories/repo/dockerImages/trainer@{digest}"
    )


def test_docker_image_name_rejects_tag_reference() -> None:
    with pytest.raises(ValueError, match="digest-pinned"):
        docker_image_name("us-east4-docker.pkg.dev/p/repo/trainer:latest")


# ---------------------------------------------------------------------------
# Cloud Storage
# ---------------------------------------------------------------------------


def test_get_object_requests_pinned_generation() -> None:
    storage, http = storage_service(ok({"name": "a.json", "generation": "7"}))

    assert get_object(storage, "gs://b/a.json#7")["generation"] == "7"
    assert "/b/b/o/a.json?generation=7" in http.requests[-1][0]


def test_list_objects_uses_folder_prefix_and_one_page_limit() -> None:
    storage, http = storage_service(ok({"items": [{"name": "p/x"}]}))

    assert list_objects(storage, "gs://b/p", max_results=1) == [{"name": "p/x"}]
    assert "prefix=p%2F" in http.requests[-1][0]
    assert "maxResults=1" in http.requests[-1][0]


def test_list_objects_passes_match_glob() -> None:
    storage, http = storage_service(ok({"items": []}))

    assert list_objects(storage, "gs://b/runs", match_glob="runs/**/r-1/**") == []
    assert "matchGlob=runs%2F%2A%2A%2Fr-1%2F%2A%2A" in http.requests[-1][0]


def test_download_prefix_keeps_relative_paths(tmp_path: Path) -> None:
    storage, _ = storage_service(
        ok({"items": [{"name": "p/"}, {"name": "p/images/1.jpg"}]}),
        ({"status": "200"}, b"jpeg"),
    )

    paths = download_prefix(storage, "gs://b/p", tmp_path)

    assert paths == [tmp_path / "images" / "1.jpg"]
    assert paths[0].read_bytes() == b"jpeg"


def test_upload_file_posts_media_to_object_name(tmp_path: Path) -> None:
    local = tmp_path / "model.pt"
    local.write_bytes(b"weights")
    storage, http = storage_service(ok({"name": "models/model.pt"}))

    assert upload_file(storage, local, "gs://b/models/model.pt")["name"] == (
        "models/model.pt"
    )
    uri, method = http.requests[-1]
    assert method == "POST"
    assert "/upload/storage/v1/b/b/o" in uri
    assert "name=models%2Fmodel.pt" in uri


# ---------------------------------------------------------------------------
# Parameter Manager
# ---------------------------------------------------------------------------


def test_render_parameter_decodes_payload_of_named_version() -> None:
    import base64

    from sightkit_learn.google_cloud import render_parameter

    payload = base64.b64encode(b'{"KEY": "value"}').decode()
    http = RecordingHttp(
        [ok(discovery("parametermanager", "v1")), ok({"renderedPayload": payload})]
    )

    assert render_parameter("p", "setup", "latest", http=http) == b'{"KEY": "value"}'
    assert http.requests[-1][0].startswith(
        "https://parametermanager.googleapis.com/v1/projects/p/locations/global/"
        "parameters/setup/versions/latest:render"
    )


# ---------------------------------------------------------------------------
# Resource Manager
# ---------------------------------------------------------------------------


def test_find_project_id_matches_name_across_pages() -> None:
    http = crm_http(
        {"projects": [project("other-1", "other")], "nextPageToken": "t"},
        {"projects": [project("wanted-1", "wanted")]},
    )

    assert find_project_id("wanted", http=http) == "wanted-1"


def test_find_project_id_ignores_inactive_projects() -> None:
    http = crm_http(
        {
            "projects": [
                project("old-1", "wanted", "DELETE_REQUESTED"),
                project("wanted-1", "wanted"),
            ]
        }
    )

    assert find_project_id("wanted", http=http) == "wanted-1"


@pytest.mark.parametrize(
    "projects",
    [[], [project("a-1", "wanted"), project("b-1", "wanted")]],
    ids=["none", "duplicate"],
)
def test_find_project_id_requires_exactly_one_match(
    projects: list[dict[str, str]],
) -> None:
    with pytest.raises(LookupError, match=f"found {len(projects)}"):
        find_project_id("wanted", http=crm_http({"projects": projects}))


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


@pytest.fixture
def proxy_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Claude Code cloud session: placeholder token, no key file."""
    monkeypatch.setenv("CLOUDSDK_AUTH_ACCESS_TOKEN", "proxy-abc12345")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("PROJECT_ID", "session-project")


def adc_file(tmp_path: Path) -> Path:
    """Write an authorized-user ADC file that google.auth parses offline."""
    path = tmp_path / "adc.json"
    path.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "client",
                "client_secret": "secret",
                "refresh_token": "refresh",
            }
        )
    )
    return path


def test_proxy_session_uses_anonymous_credentials_and_project_id(
    proxy_session: None,
) -> None:
    credentials, project_id = default_credentials()

    assert isinstance(credentials, AnonymousCredentials)
    assert project_id == "session-project"


def test_proxy_session_requires_project_id(
    proxy_session: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROJECT_ID")

    with pytest.raises(KeyError, match="PROJECT_ID"):
        default_credentials()


@pytest.mark.parametrize(
    "token",
    [None, "ya29.real-token", "proxy-abc12345"],
    ids=["no-token", "real-token", "placeholder-with-key-file"],
)
def test_adc_applies_outside_proxy_session(
    token: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if token is None:
        monkeypatch.delenv("CLOUDSDK_AUTH_ACCESS_TOKEN", raising=False)
    else:
        monkeypatch.setenv("CLOUDSDK_AUTH_ACCESS_TOKEN", token)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc_file(tmp_path)))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "adc-project")

    credentials, project_id = default_credentials()

    assert isinstance(credentials, UserCredentials)
    assert project_id == "adc-project"


def test_proxy_session_discovery_requests_carry_no_authorization(
    proxy_session: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, str]] = []

    class HeaderRecordingHttp(HttpMockSequence):
        def request(self, uri, method="GET", body=None, headers=None, **kwargs):
            sent.append(dict(headers or {}))
            return super().request(
                uri, method=method, body=body, headers=headers, **kwargs
            )

    monkeypatch.setattr(
        google_cloud,
        "build_http",
        lambda: HeaderRecordingHttp([ok({"projects": []})]),
    )

    projects = create_service("cloudresourcemanager", "v1").projects()
    google_cloud.execute(projects.list())

    assert sent
    assert all("authorization" not in {k.lower() for k in h} for h in sent)


def test_proxy_session_storage_client(proxy_session: None) -> None:
    client = storage_client()

    assert isinstance(client._credentials, AnonymousCredentials)
    assert client.project == "session-project"
