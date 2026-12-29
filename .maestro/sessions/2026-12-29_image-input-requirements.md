# Session: image-input-requirements

Date: 2026-12-29

## Commands Run

- `/capture` → wrote this summary

## Decisions

- Facts about a provider's model come only from the provider's docs. Never run a model to find or verify one. The user asked for this rule at the top of `docs/agents/project_instructions.md`.
- The inspectors therefore build no provider model. Ultralytics strides come from the architecture YAML header, TorchVision facts from weight metadata and class docs, and Hugging Face facts from Hub files, Hub metadata, and config class defaults. Classes in this repository have no provider docs, so they are still built, without passing an image.
- `fixed_input_size` is recorded only for models whose docs support it: TorchVision ViT, and ViT, DeiT, Hiera, and I-JEPA in Transformers. CLIP, SigLIP, LeViT, PVT, and MaxViT were dropped, because their evidence came from running models.
- OBB configs record 1024 pixels, the size in the Ultralytics docs, not the default 640.
- The loader turns images upright by EXIF orientation, so labels must describe the upright image.
- Preflight allows only JPEG, PNG, GIF, and WebP names, instead of blocking a list of known bad formats.
- `image_mean` and `image_std` in `model.details` are applied only to classification crops. TorchVision detection models normalize their own input.
- All claims and limits go in one issue, #149, for the maintainer to check.

## Files Changed

On `docs-image-input-requirements` (draft PR #147): corrected `docs/external_refs/image_input_requirements.md`, and posted five comments about code mistakes in `main`.

On `fix-image-input-requirements` (PR #150):

- `src/sightkit_learn/data/orientation.py` — new; reads the EXIF orientation
- `src/sightkit_learn/io_utils.py`, `data/image_measurements.py` — upright images and sizes; an error that names an animated GIF
- `src/sightkit_learn/config/` — allowed image formats, normalization fields and check
- `src/sightkit_learn/data/transforms.py`, `training/trainer.py` — normalize classification crops
- `src/sightkit_learn/models/` — adapters that read documented facts and build no provider model
- `feral-vision/conf/model/`, `src/templates/conf/model/` — OBB size facts; removed the "small build" source from 108 configs
- `docs/`, `.agents/skills/training-run/SKILL.md`, `.claude/descriptions.md` — the new behavior and known limits
- `tests/` — architecture, config contracts, image fit, measurements, and recipe fit

## Open Issues

- PR #150 is open and ready for review. Its CI result was not checked, and the user declined having it watched.
- #149 holds 15 claims to check. Some are Claude's reading of the docs, such as "fixed size" for ViT.
- No Dataset was checked for labels drawn on unrotated photos. Those labels no longer match.
- The effect of normalization on accuracy was not measured. No training was run.
- `run_augment_stage` and the sweep preview still ignore EXIF orientation.
- A WebP file with another suffix is not turned upright.
- Keypoint R-CNN and `fasterrcnn_mobilenet_v3_large_320_fpn` get no `input_size`.
- The "This repository" section in #147 will be out of date after #150 merges.
- The session-start GCP check returned 403: the key lacks access to the project. This work did not need Google Cloud.

## Next Steps

1. Check CI on #150, then review and merge it.
2. Check the claims in #149, starting with 1 (labels), 6 and 7 (fixed size), and 15 (sizes from code).
3. Look for images with an EXIF orientation from 2 to 8 in each Dataset, before the next training run.
4. Update the "This repository" section in #147, then take it out of draft.
5. Open separate issues for the augmentation orientation and the WebP suffix, if the maintainer wants them fixed.
6. Inspect any saved classifier config again to get `image_mean` and `image_std`.
