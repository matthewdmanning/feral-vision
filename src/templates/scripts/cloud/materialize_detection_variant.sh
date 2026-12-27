#!/usr/bin/env bash
set -euo pipefail

: "${GCS_URI_PREFIX:?GCS_URI_PREFIX must be set}"

: "${TRAINING_DATA_BUCKET_URI:?TRAINING_DATA_BUCKET_URI must name the dataset-only bucket}"
: "${RAW_DATASET_ARTIFACT_URI:?RAW_DATASET_ARTIFACT_URI must name the immutable raw Artifact prefix}"
: "${VARIANT_ARTIFACT_PREFIX:?VARIANT_ARTIFACT_PREFIX must name a new immutable Variant prefix}"
: "${AUGMENTATION_CONFIG_PATH:?AUGMENTATION_CONFIG_PATH must name the augmentation recipe}"

# The inline Python imports scripts.coco_detection from this production folder.
production_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$production_root${PYTHONPATH:+:$PYTHONPATH}"
retention_days="${DATASET_RETENTION_DAYS:-365}"

# Fail before any download: a Variant publishes to data/<data config>/<version>.
VARIANT_ARTIFACT_PREFIX="$VARIANT_ARTIFACT_PREFIX" python3 -c \
  'import os; from sightkit_learn.storage_layout import parse_dataset_artifact_prefix; parse_dataset_artifact_prefix(os.environ["VARIANT_ARTIFACT_PREFIX"])'

workspace_dir="$(mktemp -d)"
trap 'rm -rf "$workspace_dir"' EXIT
raw_root="$workspace_dir/raw"
labels_root="$workspace_dir/labels"
variant_root="$workspace_dir/variant"
input_path="$workspace_dir/dataset-input.json"

AUGMENTATION_CONFIG_PATH="$AUGMENTATION_CONFIG_PATH" \
RAW_DATASET_ARTIFACT_URI="$RAW_DATASET_ARTIFACT_URI" \
RAW_MANIFEST="$workspace_dir/raw-manifest.json" \
DATASET_INPUT="$input_path" \
LABELS_ROOT="$labels_root" \
RAW_ROOT="$raw_root" \
VARIANT_ROOT="$variant_root" \
python3 - <<'PY'
import json
import os
from pathlib import Path

import yaml

from sightkit_learn.data.augmentations import materialize_detection_variant
from sightkit_learn.google_cloud import create_service, download_object, download_prefix
from scripts.coco_detection import convert_coco_cat_vs_not_cat_detections

raw_uri = os.environ["RAW_DATASET_ARTIFACT_URI"].rstrip("/")
raw_root = Path(os.environ["RAW_ROOT"])
storage = create_service("storage", "v1")
download_prefix(storage, f"{raw_uri}/payload", raw_root)
download_object(
    storage, f"{raw_uri}/dataset-artifact.json", Path(os.environ["RAW_MANIFEST"])
)
raw_manifest = json.loads(Path(os.environ["RAW_MANIFEST"]).read_text())
labels_root = Path(os.environ["LABELS_ROOT"])
variant_root = Path(os.environ["VARIANT_ROOT"])
augmentation = yaml.safe_load(Path(os.environ["AUGMENTATION_CONFIG_PATH"]).read_text())

convert_coco_cat_vs_not_cat_detections(
    raw_root / "annotations" / "instances.json", raw_root / "images", labels_root
)
source_root = Path(os.environ["RAW_ROOT"]) / "yolo-source"
source_root.mkdir()
(source_root / "images").symlink_to(raw_root / "images", target_is_directory=True)
(source_root / "annotations").symlink_to(labels_root, target_is_directory=True)
materialize_detection_variant(
    source_root, variant_root, augmentation["ops"], seed=augmentation["seed"]
)
# The variant keeps the raw Artifact's description and records its lineage.
variant_input = {key: value for key, value in raw_manifest.items() if key != "files"}
variant_input["source_artifact_uri"] = raw_uri
variant_input["augmentation"] = {
    key: augmentation[key] for key in ("name", "seed", "ops")
}
variant_input["class_contract"] = {"0": "cat", "1": "not-cat"}
Path(os.environ["DATASET_INPUT"]).write_text(
    json.dumps(variant_input, indent=2, sort_keys=True) + "\n"
)
PY

TRAINING_DATA_BUCKET_URI="$TRAINING_DATA_BUCKET_URI" \
VARIANT_ARTIFACT_PREFIX="$VARIANT_ARTIFACT_PREFIX" \
VARIANT_ROOT="$variant_root" \
DATASET_INPUT="$input_path" \
RETENTION_DAYS="$retention_days" \
python3 - <<'PY'
import os
from pathlib import Path

from sightkit_learn.data.dataset_artifact import publish_dataset_artifact
from sightkit_learn.google_cloud import storage_client

print(
    publish_dataset_artifact(
        storage_client(),
        bucket_name=os.environ["TRAINING_DATA_BUCKET_URI"]
        .removeprefix(os.environ["GCS_URI_PREFIX"])
        .rstrip("/"),
        artifact_prefix=os.environ["VARIANT_ARTIFACT_PREFIX"],
        payload_root=Path(os.environ["VARIANT_ROOT"]),
        input_path=Path(os.environ["DATASET_INPUT"]),
        retention_days=int(os.environ["RETENTION_DAYS"]),
    )
)
PY
