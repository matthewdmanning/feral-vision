# Run Recipes

Run Recipes are complete Hydra entrypoints for the Engine workflow.

- `detection.yaml` is the canonical training recipe. Local training
  and container-image validation compose `runs/detection`.
- `atrw_reid.yaml` trains tiger identity classification on the Dataset that
  `acquisition/atrw_reid_train` produces. It runs locally through
  `sightkit_learn.training.trainer`. It has not run on the GPU deployment yet.

The GPU deployment trains the recipe that preflight's `--config-name` selects.
The name is this folder plus the file name: `detection.yaml` is `runs/detection`. It may override runtime locations such as
the staged dataset root. Preflight accepts only recipes in this folder.

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` own their concern-specific values. They are
not independent training deployment configurations. Acquisition configs under
`acquisition/` belong to the Data workflow and are never composed by a recipe.
