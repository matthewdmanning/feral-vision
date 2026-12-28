"""Model checkpoint staging to the training data bucket."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import create_autospec
from urllib.parse import parse_qs, urlsplit

import googleapiclient.discovery_cache
import pytest
import ultralytics
from googleapiclient.http import HttpMockSequence

from scripts.cloud import stage_model as module
from sightkit_learn.google_cloud import create_service


def write_config(path: Path, source: str) -> Path:
    path.write_text(f"architecture:\n  source: {source}\n  id: yolo11n.pt\n")
    return path


def test_stage_model_uploads_checkpoint_under_its_model_config_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "yolo11n.pt"
    checkpoint.write_bytes(b"weights")
    # Ultralytics downloads the weights when it builds the model.
    yolo = create_autospec(ultralytics.YOLO)
    yolo.return_value.ckpt_path = str(checkpoint)
    monkeypatch.setattr(ultralytics, "YOLO", yolo)
    documents = Path(googleapiclient.discovery_cache.__file__).parent / "documents"
    http = HttpMockSequence(
        [
            ({"status": "200"}, (documents / "storage.v1.json").read_text()),
            ({"status": "200"}, json.dumps({"name": "ignored"})),
        ]
    )

    uri = module.stage_model(
        write_config(tmp_path / "yolo11n_default.yaml", "ultralytics"),
        "gs://example-bucket/",
        storage=create_service("storage", "v1", http=http),
    )

    assert uri == "gs://example-bucket/model/yolo11n_default/yolo11n.pt"
    yolo.assert_called_once_with("yolo11n.pt", verbose=False)
    request_uri, method, body, _ = http.request_sequence[-1]
    parts = urlsplit(request_uri)
    assert method == "POST"
    assert parts.path == "/upload/storage/v1/b/example-bucket/o"
    assert parse_qs(parts.query)["name"] == ["model/yolo11n_default/yolo11n.pt"]
    assert b"weights" in body


def test_resolve_checkpoint_rejects_other_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only ultralytics"):
        module.resolve_checkpoint(write_config(tmp_path / "m.yaml", "huggingface"))


def test_main_requires_bucket(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv("TRAINING_DATA_BUCKET_URI", raising=False)

    assert module.main(["conf/model/x.yaml"]) == 2
    assert "TRAINING_DATA_BUCKET_URI" in capsys.readouterr().err
