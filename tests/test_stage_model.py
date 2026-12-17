"""Model checkpoint staging to the training data bucket."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.cloud import stage_model as module


def write_config(path: Path, source: str) -> Path:
    path.write_text(f"architecture:\n  source: {source}\n  id: yolo11n.pt\n")
    return path


def test_stage_model_uploads_checkpoint_under_its_model_config_name(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "yolo11n.pt"
    checkpoint.write_bytes(b"weights")
    storage = object()

    with (
        patch.object(module, "resolve_checkpoint", return_value=checkpoint),
        patch.object(module, "upload_file") as upload,
    ):
        uri = module.stage_model(
            write_config(tmp_path / "yolo11n_default.yaml", "ultralytics"),
            "gs://example-bucket/",
            storage=storage,
        )

    assert uri == "gs://example-bucket/model/yolo11n_default/yolo11n.pt"
    upload.assert_called_once_with(storage, checkpoint, uri)


def test_resolve_checkpoint_rejects_other_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only ultralytics"):
        module.resolve_checkpoint(write_config(tmp_path / "m.yaml", "huggingface"))


def test_main_requires_bucket(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv("TRAINING_DATA_BUCKET_URI", raising=False)

    assert module.main(["conf/model/x.yaml"]) == 2
    assert "TRAINING_DATA_BUCKET_URI" in capsys.readouterr().err
