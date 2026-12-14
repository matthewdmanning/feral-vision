"""Google Cloud API helpers that replace gcloud CLI calls."""

from __future__ import annotations

import json
from pathlib import Path

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from sightkit_learn.google_cloud import (
    create_service,
    docker_image_name,
    download_prefix,
    find_project_id,
    get_object,
    list_objects,
    split_gcs_uri,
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
