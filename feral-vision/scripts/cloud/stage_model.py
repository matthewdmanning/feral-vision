"""Stage an Ultralytics model checkpoint in the training data bucket.

Usage:
  uv run --frozen python scripts/cloud/stage_model.py conf/model/<model>.yaml

TRAINING_DATA_BUCKET_URI names the destination bucket. The checkpoint goes to
<bucket>/model/<model config name>/<checkpoint file name>, so the folder
shares its name with conf/model/<model config name>.yaml. Authentication uses
Application Default Credentials.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from sightkit_learn.google_cloud import create_service, upload_file
from sightkit_learn.storage_layout import model_checkpoint_name

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_checkpoint(model_config: Path) -> Path:
    """Download the configured Ultralytics checkpoint and return its local path."""
    architecture = OmegaConf.load(model_config).architecture
    if architecture.get("source") != "ultralytics" or not architecture.get("id"):
        raise ValueError(
            "only ultralytics model configs with architecture.id can be staged"
        )
    from ultralytics import YOLO

    checkpoint = Path(str(YOLO(architecture.id, verbose=False).ckpt_path)).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Ultralytics did not materialize a checkpoint: {checkpoint}"
        )
    return checkpoint


def stage_model(
    model_config: Path, bucket_uri: str, *, storage: Any | None = None
) -> str:
    """Upload the checkpoint for ``model_config`` and return its Cloud Storage URI."""
    checkpoint = resolve_checkpoint(model_config)
    name = model_checkpoint_name(model_config.stem, checkpoint.name)
    destination = f"{bucket_uri.rstrip('/')}/{name}"
    upload_file(storage or create_service("storage", "v1"), checkpoint, destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    """Stage the model named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("model_config", type=Path)
    args = parser.parse_args(argv)

    bucket_uri = os.environ.get("TRAINING_DATA_BUCKET_URI")
    if not bucket_uri:
        print(
            "TRAINING_DATA_BUCKET_URI must name the destination bucket.",
            file=sys.stderr,
        )
        return 2
    model_config = args.model_config
    if not model_config.is_absolute():
        model_config = PROJECT_ROOT / model_config
    if not model_config.is_file():
        print(f"model config does not exist: {model_config}", file=sys.stderr)
        return 2

    destination = stage_model(model_config, bucket_uri)
    print(f"staged {model_config.name} checkpoint to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
