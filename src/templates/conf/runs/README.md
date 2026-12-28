# Run Recipes

Run Recipes are complete Hydra entrypoints. The starter templates include
one: `detection.yaml`.

Local training and container-image validation compose `runs/detection`. The GPU
deployment trains the recipe that preflight's `--config-name` selects.
It may override runtime locations such as the staged dataset root. Preflight
accepts only recipes in this folder.

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` own their concern-specific values. They are
not independent training deployment configurations.
