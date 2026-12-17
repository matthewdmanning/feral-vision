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
recipe. Local training, container-image validation, and the GPU deployment all
compose it. Deployment may override runtime locations such as `data.root`, but
it must not select a different Run Recipe. Other recipes under `runs/`, such as
[`runs/atrw_reid.yaml`](runs/atrw_reid.yaml), run locally; see
[the Run Recipes README](runs/README.md).

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` remain implementation components of recipes;
they are not additional deployment configurations.

## Data workflow

[`acquisition/`](acquisition/README.md) holds one config per data source for
`scripts/acquire.py`. It is the starting point for bringing in a new Dataset,
including Cloud Storage–hosted and archived sources.

Cloud infrastructure and image-build inputs are intentionally not represented
as Hydra configuration. GPU infrastructure is owned by
`terraform/runs/detection/`, and the canonical training image is built through
`deploy/Dockerfile.gcp` and `deploy/cloudbuild.training-image.yaml`.
