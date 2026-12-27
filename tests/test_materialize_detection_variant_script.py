"""Run the detection Variant script end to end against local stand-in objects."""

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "feral-vision/scripts/cloud/materialize_detection_variant.sh"

# Loaded by every Python process the script starts, so no request leaves it.
_SITECUSTOMIZE = """
import os
import shutil
from pathlib import Path
from unittest.mock import create_autospec

from google.cloud import storage

from sightkit_learn import google_cloud

raw = Path(os.environ["FAKE_RAW"])
published = Path(os.environ["FAKE_PUBLISHED"])


def blob(name):
    item = create_autospec(storage.Blob, instance=True)
    item.retention = create_autospec(storage.blob.Retention, instance=True)
    item.generation = 1
    target = published / name
    target.parent.mkdir(parents=True, exist_ok=True)
    item.upload_from_filename.side_effect = lambda path, **_: shutil.copy(path, target)
    item.upload_from_string.side_effect = lambda data, **_: target.write_text(data)
    return item


client = create_autospec(storage.Client, instance=True)
client.bucket.return_value.blob.side_effect = blob
google_cloud.storage_client = lambda: client
google_cloud.create_service = lambda *args, **kwargs: None
google_cloud.download_prefix = lambda _, uri, directory: shutil.copytree(
    raw / "payload", directory, dirs_exist_ok=True
)
google_cloud.download_object = lambda _, uri, path: shutil.copy(
    raw / "dataset-artifact.json", path
)
"""


def test_script_publishes_augmented_variant_with_source_lineage(tmp_path):
    """The script converts, augments and publishes a Variant and its manifest."""
    raw, published, shim = (tmp_path / name for name in ("raw", "published", "shim"))
    (raw / "payload/images").mkdir(parents=True)
    (raw / "payload/annotations").mkdir()
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    cv2.imwrite(str(raw / "payload/images/a.jpg"), np.full((64, 80, 3), 127, np.uint8))
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 80, "height": 64}],
        "categories": [{"id": 17, "name": "cat"}],
        "annotations": [{"image_id": 1, "category_id": 17, "bbox": [0, 0, 80, 64]}],
    }
    (raw / "payload/annotations/instances.json").write_text(json.dumps(coco))
    manifest = {"dataset": "coco", "files": {"images/a.jpg": {}}}
    (raw / "dataset-artifact.json").write_text(json.dumps(manifest))

    subprocess.run(
        ["bash", str(SCRIPT)],
        check=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(shim),
            "FAKE_RAW": str(raw),
            "FAKE_PUBLISHED": str(published),
            "GCS_URI_PREFIX": "gs://",
            "TRAINING_DATA_BUCKET_URI": "gs://bucket",
            "RAW_DATASET_ARTIFACT_URI": "gs://bucket/data/coco_train2017/v1",
            "VARIANT_ARTIFACT_PREFIX": "data/coco_animals_augmented/v1",
            "AUGMENTATION_CONFIG_PATH": str(
                ROOT
                / "feral-vision/conf/augmentation/coco_animals_detection_augmented.yaml"
            ),
        },
    )

    prefix = published / "data/coco_animals_augmented/v1"
    result = json.loads((prefix / "dataset-artifact.json").read_text())
    assert result["dataset"] == "coco"
    assert result["source_artifact_uri"] == "gs://bucket/data/coco_train2017/v1"
    assert result["augmentation"]["seed"] == 42
    assert set(result["files"]) == {
        "images/a.jpg",
        "annotations/a.txt",
        "annotations/names.yaml",
    }
    assert (prefix / "payload/annotations/a.txt").read_text().startswith("0 ")
