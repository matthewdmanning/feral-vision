"""Tests for staging a Dataset Artifact from Cloud Storage onto local disk."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest
from google.cloud.storage import transfer_manager

from sightkit_learn.data import stage_dataset_artifact as stage

BASE = "gs://bucket/data/coco_animals/v1"


class FakeBlob:
    def __init__(self, name: str, data: bytes = b"", md5: bool = True) -> None:
        self.name = name
        self.data = data
        self.md5_hash = (
            base64.b64encode(hashlib.md5(data).digest()).decode() if md5 else None
        )
        self.generation: int | None = None

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self.data)


class FakeBucket:
    def __init__(self, client: FakeClient) -> None:
        self.client = client

    def get_blob(self, name: str, generation: int | None = None) -> FakeBlob | None:
        blob = self.client.objects.get(name)
        if blob is None or (generation is not None and generation != blob.generation):
            return None
        return blob

    def blob(self, name: str, generation: int | None = None) -> FakeBlob:
        self.client.reads.append((name, generation))
        return self.client.objects[name]


class FakeClient:
    def __init__(self, blobs: list[FakeBlob]) -> None:
        self.objects = {blob.name: blob for blob in blobs}
        self.reads: list[tuple[str, int | None]] = []

    def bucket(self, name: str) -> FakeBucket:
        assert name == "bucket"
        return FakeBucket(self)

    def list_blobs(
        self, bucket: str, prefix: str, max_results: int | None = None
    ) -> list[FakeBlob]:
        found = [blob for name, blob in self.objects.items() if name.startswith(prefix)]
        return found[:max_results] if max_results else found


def _artifact() -> FakeClient:
    annotation = FakeBlob(
        "data/coco_animals/v1/payload/annotations/instances.json", b"[]"
    )
    annotation.generation = 7
    return FakeClient(
        [
            FakeBlob("data/coco_animals/v1/payload/images/", b""),
            FakeBlob("data/coco_animals/v1/payload/images/a.jpg", b"aaa"),
            FakeBlob("data/coco_animals/v1/payload/images/sub/b.jpg", b"bbb"),
            annotation,
            FakeBlob("data/coco_animals/v1/dataset-artifact.json", b'{"files": 2}'),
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


def test_verify_passes_for_a_complete_artifact() -> None:
    stage.verify_dataset_artifact(_artifact(), BASE, 7)


@pytest.mark.parametrize(
    ("missing", "generation", "message"),
    [
        ("data/coco_animals/v1/dataset-artifact.json", 7, "dataset-artifact.json"),
        (None, 8, "instances.json#8"),
    ],
)
def test_verify_names_the_missing_part(
    missing: str | None, generation: int, message: str
) -> None:
    client = _artifact()
    if missing:
        del client.objects[missing]

    with pytest.raises(FileNotFoundError, match=message):
        stage.verify_dataset_artifact(client, BASE, generation)


def test_verify_requires_images() -> None:
    client = _artifact()
    for name in [n for n in client.objects if "/images/" in n]:
        del client.objects[name]

    with pytest.raises(FileNotFoundError, match="no images"):
        stage.verify_dataset_artifact(client, BASE, 7)


def test_stage_downloads_images_in_threads_and_pins_the_annotation(
    tmp_path: Path, downloads: list[dict[str, Any]]
) -> None:
    client = _artifact()

    counts = stage.stage_dataset_artifact(client, BASE, 7, tmp_path)

    assert counts == (2, 0)
    assert (tmp_path / "images" / "a.jpg").read_bytes() == b"aaa"
    assert (tmp_path / "images" / "sub" / "b.jpg").read_bytes() == b"bbb"
    assert (tmp_path / "annotations" / "instances.json").read_bytes() == b"[]"
    assert (tmp_path / "dataset-artifact.json").read_bytes() == b'{"files": 2}'
    assert (
        "data/coco_animals/v1/payload/annotations/instances.json",
        7,
    ) in client.reads
    (call,) = downloads
    assert call["worker_type"] == transfer_manager.THREAD
    assert call["max_workers"] == stage.DOWNLOAD_WORKERS
    assert call["raise_exception"] is True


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

    code = stage.main(["verify", "--dataset-uri", BASE, "--annotation-generation", "7"])

    assert code == 1
    assert "[stage-dataset] FAIL   verify: FileNotFoundError" in capsys.readouterr().err


def test_main_lets_unexpected_errors_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise TypeError("bug")

    monkeypatch.setattr(stage, "storage_client", broken)

    with pytest.raises(TypeError, match="bug"):
        stage.main(["verify", "--dataset-uri", BASE, "--annotation-generation", "7"])


def test_stage_requires_a_destination() -> None:
    with pytest.raises(SystemExit) as raised:
        stage.main(["stage", "--dataset-uri", BASE, "--annotation-generation", "7"])
    assert raised.value.code == 2
