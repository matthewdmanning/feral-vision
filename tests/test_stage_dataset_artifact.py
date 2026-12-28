"""Tests for staging a Dataset Artifact from Cloud Storage onto local disk."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
import responses
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage
from requests import PreparedRequest
from responses.matchers import query_param_matcher

from sightkit_learn.data import stage_dataset_artifact as stage

BASE = "gs://bucket/data/coco_animals/v1"
PREFIX = "data/coco_animals/v1"
MANIFEST = f"{PREFIX}/dataset-artifact.json"
API = "https://storage.googleapis.com"
IMAGES = {"images/a.jpg": b"aaa", "images/sub/b.jpg": b"bbb"}
# Staging never reads the annotation format, so two layouts are enough: with
# annotation files, and class directories without any.
FORMATS = {
    "coco": {**IMAGES, "annotations/instances.json": b"{}"},
    "class_directories": {"images/001/a.jpg": b"aaa", "images/002/b.jpg": b"bbb"},
}

# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------

# Object name -> (content, generation), as Cloud Storage holds it.
Objects = dict[str, tuple[bytes, int]]


@pytest.fixture
def api() -> Iterator[responses.RequestsMock]:
    """Answer the real client's HTTP requests; any other request fails at once.

    Without the 400 reply, an unexpected request is a connection error, which
    Google's client retries for two minutes.
    """
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:

        def unexpected(request: PreparedRequest) -> tuple[bool, str]:
            others = [reply for reply in mock.registered() if reply is not fallback]
            return not any(reply.matches(request)[0] for reply in others), ""

        fallback = mock.get(re.compile(".*"), status=400, match=[unexpected])
        yield mock


@pytest.fixture
def client() -> storage.Client:
    """Google's real Cloud Storage client, without credentials."""
    return storage.Client(project="project", credentials=AnonymousCredentials())


def _artifact(payload: dict[str, bytes] = FORMATS["coco"]) -> Objects:
    """Return the objects of one published Dataset Artifact."""
    objects = {
        f"{PREFIX}/payload/{name}": (data, generation)
        for generation, (name, data) in enumerate(payload.items(), start=10)
    }
    files = {
        name: {
            "generation": objects[f"{PREFIX}/payload/{name}"][1],
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for name, data in payload.items()
    }
    manifest = json.dumps({"dataset": "test", "files": files}).encode()
    return {f"{PREFIX}/payload/images/": (b"", 1), **objects, MANIFEST: (manifest, 7)}


def _metadata(name: str, data: bytes, generation: int) -> dict[str, str]:
    """Return object metadata as the JSON API sends it, with a string generation."""
    return {
        "name": name,
        "bucket": "bucket",
        "generation": str(generation),
        "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode(),
    }


def _serve(
    api: responses.RequestsMock, objects: Objects, folder: str = f"{PREFIX}/payload/"
) -> None:
    """Register the listing of ``folder`` and the metadata and content of each object."""
    api.get(
        f"{API}/storage/v1/b/bucket/o",
        json={
            "items": [
                _metadata(name, *stored)
                for name, stored in objects.items()
                if name.startswith(folder)
            ]
        },
        match=[query_param_matcher({"prefix": folder}, strict_match=False)],
    )
    for name, (data, generation) in objects.items():
        path = f"b/bucket/o/{quote(name, safe='')}"
        api.get(
            f"{API}/storage/v1/{path}",
            json=_metadata(name, data, generation),
            match=[query_param_matcher({"generation": generation}, strict_match=False)],
        )
        api.get(f"{API}/download/storage/v1/{path}", body=data)


# ---------------------------------------------------------------------------
# Staging and verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", FORMATS.values(), ids=FORMATS)
def test_payload_is_staged_whole(
    payload: dict[str, bytes],
    tmp_path: Path,
    api: responses.RequestsMock,
    client: storage.Client,
) -> None:
    objects = _artifact(payload)
    _serve(api, objects)

    counts = stage.stage_dataset_artifact(client, BASE, 7, tmp_path)

    assert counts == (len(payload), 0)
    for name, data in payload.items():
        assert (tmp_path / name).read_bytes() == data
    assert (tmp_path / "dataset-artifact.json").read_bytes() == objects[MANIFEST][0]


def test_verify_requires_the_pinned_manifest(
    api: responses.RequestsMock, client: storage.Client
) -> None:
    api.get(
        f"{API}/storage/v1/b/bucket/o/{quote(MANIFEST, safe='')}",
        status=404,
        match=[query_param_matcher({"generation": 8}, strict_match=False)],
    )

    with pytest.raises(FileNotFoundError, match="dataset-artifact.json#8"):
        stage.verify_dataset_artifact(client, BASE, 8)


def test_verify_rejects_a_missing_payload_file(
    api: responses.RequestsMock, client: storage.Client
) -> None:
    objects = _artifact()
    del objects[f"{PREFIX}/payload/annotations/instances.json"]
    _serve(api, objects)

    with pytest.raises(ValueError, match="missing: annotations/instances.json"):
        stage.verify_dataset_artifact(client, BASE, 7)


def test_verify_rejects_a_replaced_payload_file(
    api: responses.RequestsMock, client: storage.Client
) -> None:
    objects = _artifact()
    objects[f"{PREFIX}/payload/images/a.jpg"] = (b"aaa", 99)
    _serve(api, objects)

    with pytest.raises(ValueError, match="replaced: images/a.jpg"):
        stage.verify_dataset_artifact(client, BASE, 7)


def test_verify_rejects_an_unlisted_payload_file(
    api: responses.RequestsMock, client: storage.Client
) -> None:
    objects = _artifact()
    objects[f"{PREFIX}/payload/images/extra.jpg"] = (b"x", 1)
    _serve(api, objects)

    with pytest.raises(ValueError, match=r"not in dataset-artifact.json: images/extra"):
        stage.verify_dataset_artifact(client, BASE, 7)


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ([], "lists no payload files"),
        ({"dataset": "old"}, "lists no payload files"),
        ({"files": {"images/a.jpg": {"sha256": "0"}}}, "no generation and sha256"),
        (
            {"files": {"images/a.jpg": {"generation": None, "sha256": "0"}}},
            "no generation and sha256",
        ),
        (
            {"files": {"annotations/a.txt": {"generation": 1, "sha256": "0"}}},
            "lists no images",
        ),
    ],
)
def test_manifest_must_pin_every_file(manifest: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        stage.manifest_files(manifest)


def test_stage_rejects_content_that_differs_from_the_manifest(
    tmp_path: Path, api: responses.RequestsMock, client: storage.Client
) -> None:
    objects = _artifact()
    objects[f"{PREFIX}/payload/images/a.jpg"] = (b"changed", 10)
    _serve(api, objects)

    with pytest.raises(ValueError, match="does not match .*images/a.jpg"):
        stage.stage_dataset_artifact(client, BASE, 7, tmp_path)


def test_sync_skips_files_whose_md5_matches(
    tmp_path: Path, api: responses.RequestsMock, client: storage.Client
) -> None:
    _serve(api, _artifact(), folder=f"{PREFIX}/payload/images/")
    (tmp_path / "a.jpg").write_bytes(b"aaa")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.jpg").write_bytes(b"stale")

    counts = stage.sync_prefix(client, f"{BASE}/payload/images", tmp_path)

    assert counts == (1, 1)
    downloads = [
        call.request.url for call in api.calls if "/download/" in call.request.url
    ]
    assert len(downloads) == 1
    assert quote("images/sub/b.jpg", safe="") in downloads[0]
    assert (tmp_path / "sub" / "b.jpg").read_bytes() == b"bbb"


def test_sync_refuses_names_that_leave_the_destination(
    tmp_path: Path, api: responses.RequestsMock, client: storage.Client
) -> None:
    folder = f"{PREFIX}/payload/images/"
    _serve(api, {f"{folder}../../escape.jpg": (b"x", 1)}, folder=folder)

    with pytest.raises(ValueError, match="leaves the destination"):
        stage.sync_prefix(client, f"{BASE}/payload/images", tmp_path)


def test_main_reports_one_fail_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    api: responses.RequestsMock,
) -> None:
    # A Claude Code cloud session gets a real client with no credentials.
    monkeypatch.setenv("CLOUDSDK_AUTH_ACCESS_TOKEN", "proxy-placeholder")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("PROJECT_ID", "project")
    api.get(f"{API}/storage/v1/b/bucket/o/{quote(MANIFEST, safe='')}", status=404)

    code = stage.main(["verify", "--dataset-uri", BASE, "--manifest-generation", "7"])

    assert code == 1
    assert "[stage-dataset] FAIL   verify: FileNotFoundError" in capsys.readouterr().err


def test_stage_requires_a_destination() -> None:
    with pytest.raises(SystemExit) as raised:
        stage.main(["stage", "--dataset-uri", BASE, "--manifest-generation", "7"])
    assert raised.value.code == 2
