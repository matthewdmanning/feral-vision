# Image fit, slice D: Fit check and agent guidance

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

A, B, and C supply facts and actions. This slice joins them. It stops bad settings before a paid GPU run, and tells the workflow agent how to choose. The [`training-run` skill][d-skill] replaced test runs with config checks, so the check must run without a GPU.

## References

- Skill: [step 2][d-s2], [step 3 table][d-s3], [step 4][d-s4], [handoff record][d-hand]
- Command pattern to copy: [`training.trainer.main`][d-main]
- Contract test to extend: [`test_config_contracts.py`][d-test]
- Load the `writing-for-agents` skill before editing the skill file.
- External: [COCO size classes][x-coco] ("small" is under 32 × 32 px)

## Work

1. Add `check_image_fit(cfg)` (contract 4). It raises when:
   - `check_image_size` fails;
   - `required_image_channels` fails (#120). Call it here; do not repeat its rule;
   - `pad` or `crop_to_box` is set, but a custom `train.dataloader` has no `FitImage`;
   - `pad` is set for `semantic_segmentation`, and the loss does not ignore `MASK_FILL` (`train.loss_fn.ignore_index`);
   - a custom `train.dataloader` has an image transform that is not known to be deterministic.
     Keep a short list of known ones: `FitImage`, Albumentations `Resize`, `LongestMaxSize`, `PadIfNeeded`, `CenterCrop`, `ToFloat`, and `Normalize` with `p=1.0`, and TorchVision v2 `Compose`, `ToImage`, `Resize`, `CenterCrop`, `Pad`, `ToDtype`, `Normalize`, `Grayscale`, and `RGB`.
2. Call it first in `build_dataloader`.
3. Add a report command that prints JSON:

   ```bash
   uv run --frozen python -m sightkit_learn.data.image_fit \
     --config-dir feral-vision/conf --config-name runs/detection data.root=<path>
   ```

   - It shows model needs, the Dataset summary, and median animal size after each fit.
   - It runs `check_changes` (contract 5) and shows verified, unknown, or the mismatch.
   - It exits nonzero on a failed check, on a change without a record, or when `crop_to_box` finds no boxes. Unknown is a warning.
4. Add `log_image_changes(cfg)` to [`training/tracking.py`][d-track]. Call it in `Trainer.fit`, beside `log_dataset_lineage`.
   - It logs one program record for the changes made while loading: `fit`, `image_size`, `crop_margin`, and the channel mode. For a custom `train.dataloader`, it logs that loader's settings.
   - `input_id` comes from `dataset-artifact.json`. It is `None` when the Dataset has no manifest.
   - It also logs the Dataset's `image-changes.jsonl`, when there is one.
5. Update the skill:
   - Step 2: the model config must have `details`.
   - Step 3: choose `data.fit` with the table below. Add rows for size and channels.
   - Step 4: run the report on a local copy or sample. A mismatch returns to step 3.
   - Handoff record: add `image_size` and `image_fit`, with a one-line reason.
6. Add the command to the training guide.

## Guidance text for the skill

| | `resize` | `pad` | `crop_to_box` |
| --- | --- | --- | --- |
| Model purpose | Classify a whole scene, or outline animals | Find or count animals in a scene | Identify or describe one animal: identity, coat, ear tip |
| Choose when | Images are nearly square or already cropped, or masks must not get a border | The model is a detector, or image shapes vary | Fine detail matters, the animal is a small part of the image, and boxes are reliable |
| At inference | Works on full images, stretched the same way | Works on full images; Ultralytics prediction already pads | Needs a detector to supply boxes first |
| Main risk | Animals in long or tall images look distorted | Small animals lose detail, and the border holds no information | A detector sees little background, so false positives rise |

- Both `resize` and `pad` shrink large images. If animals fall under about 32 px, raise `image_size` first.
- For a detector, crop only when inference also runs on crops.
- If still unsure, use `pad` for detection and `resize` otherwise.

## Verification

- Each bad setting raises its own error.
- A contract test runs `check_image_fit` on every recipe in `conf/runs/`.
- Run the report on a small YOLO Dataset with each fit. Check the exit codes.
- A random transform in a custom loader fails the check. The `atrw_reid` recipe passes.
- An unrecorded edit makes the report fail. A recorded one passes.
- With the `mlflow_database_uri` fixture and no model, `log_image_changes` stores the program record and the Dataset's records in an active run.
- `FitImage` gives the same pixels twice for each fit, which its program record relies on.
- **Whole feature:** a test runs the report, then loads one batch, on mixed-size images with each fit. It checks the batch's type and shape.

[d-skill]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md
[d-hand]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L29
[d-s2]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L96
[d-s3]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L137
[d-s4]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L165
[d-track]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/training/tracking.py#L68
[d-main]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/training/trainer.py#L463
[d-test]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/tests/test_config_contracts.py
[x-coco]: https://cocodataset.org/#detection-eval
