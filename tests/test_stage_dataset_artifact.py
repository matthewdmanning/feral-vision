"""Tests for staging a Dataset Artifact from Cloud Storage onto local disk."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from google.cloud.storage import transfer_manager

from sightkit_learn.data import stage_dataset_artifact as stage

BASE = "gs://bucket/data/coco_animals/v1"


class FakeBlob:
    def __init__(self, name: str, data: bytes = b"", generation: int = 1) -> None:
        self.name = name
        self.data = data
        self.md5_hash = base64.b64encode(hashlib.md5(data).digest()).decode()
        self.generation = generation

    def download_as_bytes(self) -> bytes:
        return self.data


class FakeBucket:
    def __init__(self, client: FakeClient) -> None:
        self.client = client

    def get_blob(self, name: str, generation: int | None = None) -> FakeBlob | None:
        blob = self.client.objects.get(name)
        if blob is None or (generation is not None and generation != blob.generation):
            return None
        return blob


class FakeClient:
    def __init__(self, blobs: list[FakeBlob]) -> None:
        self.objects = {blob.name: blob for blob in blobs}

    def bucket(self, name: str) -> FakeBucket:
        assert name == "bucket"
        return FakeBucket(self)

    def list_blobs(
        self, bucket: str, prefix: str, max_results: int | None = None
    ) -> list[FakeBlob]:
        found = [blob for name, blob in self.objects.items() if name.startswith(prefix)]
        return found[:max_results] if max_results else found


PREFIX = "data/coco_animals/v1"
IMAGES = {"images/a.jpg": b"aaa", "images/sub/b.jpg": b"bbb"}
# Layouts of common formats: one file for the Dataset, one file per image,
# nested folders, masks, and class directories with no annotation file.
FORMATS = {
    "coco": {**IMAGES, "annotations/instances.json": b"{}"},
    "yolo": {
        **IMAGES,
        "annotations/a.txt": b"0 .5 .5 1 1",
        "annotations/names.yaml": b"",
    },
    "voc": {**IMAGES, "annotations/a.xml": b"<annotation/>"},
    "csv": {**IMAGES, "annotations/labels/list.csv": b"1,a.jpg"},
    "masks": {**IMAGES, "annotations/a.png": b"png"},
    "class_directories": {"images/001/a.jpg": b"aaa", "images/002/b.jpg": b"bbb"},
}


def _artifact(payload: dict[str, bytes] = FORMATS["coco"]) -> FakeClient:
    blobs = [
        FakeBlob(f"{PREFIX}/payload/{name}", data, generation)
        for generation, (name, data) in enumerate(payload.items(), start=10)
    ]
    files = {
        name: {
            "generation": blob.generation,
            "sha256": hashlib.sha256(blob.data).hexdigest(),
        }
        for name, blob in zip(payload, blobs, strict=True)
    }
    manifest = json.dumps({"dataset": "test", "files": files}).encode()
    return FakeClient(
        [
            FakeBlob(f"{PREFIX}/payload/images/"),
            *blobs,
            FakeBlob(f"{PREFIX}/dataset-artifact.json", manifest, 7),
        ]
    )


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the parallel downloader with one that copies fake objects."""
    calls: list[dict[str, Any]] = []

    def fake_download_many_to_path(
        bucket: FakeBucket, blob_names: list[str], **kwargs: Any
    ) -> list[None]:
        calls.append({"names": list(blob_names), **kwargs})
        for name in blob_names:
            path = Path(kwargs["destination_directory"], name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                bucket.client.objects[kwargs["blob_name_prefix"] + name].data
            )
        return [None] * len(blob_names)

    monkeypatch.setattr(
        transfer_manager, "download_many_to_path", fake_download_many_to_path
    )
    return calls


@pytest.mark.parametrize("payload", FORMATS.values(), ids=FORMATS)
def test_every_annotation_format_is_staged_whole(
    payload: dict[str, bytes], tmp_path: Path, downloads: list[dict[str, Any]]
) -> None:
    client = _artifact(payload)

    counts = stage.stage_dataset_artifact(client, BASE, 7, tmp_path)

    assert counts == (len(payload), 0)
    for name, data in payload.items():
        assert (tmp_path / name).read_bytes() == data
    manifest = client.objects[f"{PREFIX}/dataset-artifact.json"].data
    assert (tmp_path / "dataset-artifact.json").read_bytes() == manifest
    (call,) = downloads
    assert call["worker_type"] == transfer_manager.THREAD
    assert call["max_workers"] == stage.DOWNLOAD_WORKERS
    assert call["raise_exception"] is True


def test_verify_requires_the_pinned_manifest() -> None:
    with pytest.raises(FileNotFoundError, match="dataset-artifact.json#8"):
        stage.verify_dataset_artifact(_artifact(), BASE, 8)


def test_verify_rejects_a_missing_payload_file() -> None:
    client = _artifact()
    del client.objects[f"{PREFIX}/payload/annotations/instances.json"]

    with pytest.raises(ValueError, match="missing: annotations/instances.json"):
        stage.verify_dataset_artifact(client, BASE, 7)


def test_verify_rejects_a_replaced_payload_file() -> None:
    client = _artifact()
    client.objects[f"{PREFIX}/payload/images/a.jpg"].generation = 99

    with pytest.raises(ValueError, match="replaced: images/a.jpg"):
        stage.verify_dataset_artifact(client, BASE, 7)


def test_verify_rejects_an_unlisted_payload_file() -> None:
    client = _artifact()
    extra = FakeBlob(f"{PREFIX}/payload/images/extra.jpg", b"x")
    client.objects[extra.name] = extra

    with pytest.raises(ValueError, match=r"not in dataset-artifact.json: images/extra"):
        stage.verify_dataset_artifact(client, BASE, 7)


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ([], "lists no payload files"),
        ({"dataset": "old"}, "lists no payload files"),
        ({"files": {"images/a.jpg": {"sha256": "0"}}}, "no generation and sha256"),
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
    tmp_path: Path, downloads: list[dict[str, Any]]
) -> None:
    client = _artifact()
    client.objects[f"{PREFIX}/payload/images/a.jpg"].data = b"changed"

    with pytest.raises(ValueError, match="does not match .*images/a.jpg"):
        stage.stage_dataset_artifact(client, BASE, 7, tmp_path)


def test_sync_skips_files_whose_md5_matches(
    tmp_path: Path, downloads: list[dict[str, Any]]
) -> None:
    client = _artifact()
    (tmp_path / "a.jpg").write_bytes(b"aaa")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.jpg").write_bytes(b"stale")

    counts = stage.sync_prefix(client, f"{BASE}/payload/images", tmp_path)

    assert counts == (1, 1)
    assert downloads[0]["names"] == ["sub/b.jpg"]
    assert (tmp_path / "sub" / "b.jpg").read_bytes() == b"bbb"


def test_sync_refuses_names_that_leave_the_destination(tmp_path: Path) -> None:
    client = FakeClient([FakeBlob("data/x/v1/payload/images/../../escape.jpg", b"x")])

    with pytest.raises(ValueError, match="leaves the destination"):
        stage.sync_prefix(client, "gs://bucket/data/x/v1/payload/images", tmp_path)


def test_main_reports_one_fail_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _artifact()
    del client.objects["data/coco_animals/v1/dataset-artifact.json"]
    monkeypatch.setattr(stage, "storage_client", lambda: client)

    code = stage.main(["verify", "--dataset-uri", BASE, "--manifest-generation", "7"])

    assert code == 1
    assert "[stage-dataset] FAIL   verify: FileNotFoundError" in capsys.readouterr().err


def test_main_lets_unexpected_errors_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise TypeError("bug")

    monkeypatch.setattr(stage, "storage_client", broken)

    with pytest.raises(TypeError, match="bug"):
        stage.main(["verify", "--dataset-uri", BASE, "--manifest-generation", "7"])


def test_stage_requires_a_destination() -> None:
    with pytest.raises(SystemExit) as raised:
        stage.main(["stage", "--dataset-uri", BASE, "--manifest-generation", "7"])
    assert raised.value.code == 2
