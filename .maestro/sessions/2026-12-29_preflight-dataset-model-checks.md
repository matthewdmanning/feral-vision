# Session: preflight-dataset-model-checks

Date: 2026-12-29

## Commands Run

- `/refine` → added model input checks and config verification against provider docs to the `training-run` skill
- `/capture` → wrote this summary

## Decisions

- Preflight compares the Dataset, the Run Recipe, and the model before a VM exists. `FAIL` blocks; `WARN` means that nothing states the fact, or that the difference can be deliberate.
- The rules live in `sightkit_learn.config.requirements`, so preflight, `cloud_preflight.py`, and `check_recipe.py` share them.
- Model size facts come from the provider's docs. For a model defined by code, read its comments and input layer.
- Test the checks with realistic Datasets, as the user asked: real pet photos with labels from the repository's converters. The checks must agree with the built-in loader.
- Sample at most 20 label files. A full download is slow, and a few files show a wrong format.
- Block BMP, TIFF, AVIF, and HEIC until a converter exists.

## Files Changed

Merged in #127, #140, and #143:

- `src/sightkit_learn/config/requirements.py` — the recipe, image, label, and class checks
- `src/sightkit_learn/models/architecture.py` — `check_image_size` rejects sizes below 1
- `terraform/preflight/preflight.py`, `scripts/cloud_preflight.py`, `scripts/check_recipe.py` — run the checks, in `feral-vision/` and `src/templates/`
- `feral-vision/conf/model/` and `models/registry/model_registry.json` — size facts and doc links for the pose models
- `tests/test_recipe_fit.py`, `tests/test_training_deployment.py`, `tests/test_cloud_preflight.py` — tests
- `docs/agents/data.md`, `docs/guide/`, `.agents/skills/training-run/SKILL.md` — documentation

## Open Issues

- #142: converter for BMP, TIFF, AVIF, and HEIC, then the workflow and preflight updates.
- #139: seven YOLO configs have no doc link. The user said that this is being fixed elsewhere.
- No live preflight has run with these checks. The session's Google Cloud key gets a 403.
- `coco_to_yolo` writes polygon rows, which the built-in box loader cannot use. Preflight blocks them when a sampled file has one.
- A misspelled Ultralytics class name gives only a warning.
- Most Dataset checks do not cover a custom `train.dataloader`, such as in `atrw_reid`.
- The merged branches `feat-model-input-size-detection` and `feat-preflight-dataset-model-checks` still exist on GitHub. The session proxy refused to delete them.

## Next Steps

1. Delete the two merged branches from the GitHub branches page.
2. Run preflight for `detection` with working Google Cloud access, and read each `WARN`.
3. Build the converter in #142. First check which formats TorchCodec reads.
4. Decide whether a misspelled Ultralytics class name should fail `model_task`.
