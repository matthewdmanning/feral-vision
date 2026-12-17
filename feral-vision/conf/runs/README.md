# Run Recipes

Run Recipes are complete Hydra entrypoints for the Engine workflow.

- `detection.yaml` is the canonical training recipe. Local training,
  container-image validation, and GPU deployment all compose `runs/detection`.
  Runtime locations such as the staged dataset root may be overridden, but GPU
  deployment must not select another recipe.
- `atrw_reid.yaml` trains tiger identity classification on the Dataset that
  `acquisition/atrw_reid_train` produces. It runs locally through
  `sightkit_learn.training.trainer`; it has no GPU deployment.

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` own their concern-specific values. They are
not independent training deployment configurations. Acquisition configs under
`acquisition/` belong to the Data workflow and are never composed by a recipe.
