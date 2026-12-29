# Configuration

## Purpose

`conf/` holds version-controlled model, data, training, inference, tracking, and
augmentation values. Python schemas own field contracts; YAML files own the
values selected by the executable Run Recipe.

Group and file names here are also Cloud Storage folder names: a Dataset
version for `data/atrw_reid.yaml` is published under `data/atrw_reid/<version>/`.
See [Bucket layout](../../docs/agents/bucket-layout.md).

## Run Recipes

[`runs/detection.yaml`](runs/detection.yaml) is the canonical training
recipe. Local training and container-image validation compose it. The GPU deployment
trains the recipe that preflight's `--config-name` selects and may
override runtime locations such as `data.root`. For the other recipes, such as
[`runs/atrw_reid.yaml`](runs/atrw_reid.yaml), see
[the Run Recipes README](runs/README.md).

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` remain implementation components of recipes;
they are not additional deployment configurations.

## Data workflow

[`acquisition/`](acquisition/README.md) holds one config per data source for
`scripts/acquire.py`. It is the starting point for bringing in a new Dataset,
including Cloud Storage–hosted and archived sources.

[`conversion/`](conversion/README.md) converts BMP, TIFF, and AVIF images,
which the built-in loader cannot read, with `scripts/convert_images.py`. Run it
before a Dataset is registered and published. Convert HEIC images yourself first.

Cloud infrastructure and image-build inputs are intentionally not represented
as Hydra configuration. GPU infrastructure is owned by
`terraform/runs/training_vm/`, and the canonical training image is built through
`deploy/Dockerfile.gcp` and `deploy/cloudbuild.training-image.yaml`.
