# Configuration

## Purpose

`conf/` holds version-controlled model, data, training, inference, tracking, and
augmentation values. Python schemas own field contracts; YAML files own the
values selected by the executable Run Recipe.

## Canonical training recipe

The starter templates include one complete training Run Recipe:

- [`runs/detection.yaml`](runs/detection.yaml)

Local training and container-image validation compose that recipe. The GPU
deployment trains the recipe that preflight's `--config-name` selects
and may override runtime locations such as `data.root`.

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` remain implementation components of
recipes; they are not additional deployment configurations.

## Data workflow

[`conversion/`](conversion/README.md) converts BMP, TIFF, and AVIF images,
which the built-in loader cannot read, with `scripts/convert_images.py`. Run it
before a Dataset is registered and published. Convert HEIC images yourself first.

Cloud infrastructure and image-build inputs are intentionally not represented
as Hydra configuration. GPU infrastructure is owned by
`terraform/runs/training_vm/`, and the canonical training image is built through
`deploy/Dockerfile.gcp` and `deploy/cloudbuild.training-image.yaml`.
