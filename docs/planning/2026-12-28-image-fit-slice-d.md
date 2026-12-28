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
   - the built-in loader is used and `in_channels` is known but not 1 or 3;
   - `crop_to_box` is set, but a custom `train.dataloader` has no `FitImage`.
2. Call it first in `build_dataloader`.
3. Add a report command that prints JSON:

   ```bash
   uv run --frozen python -m sightkit_learn.data.image_fit \
     --config-dir feral-vision/conf --config-name runs/detection data.root=<path>
   ```

   - It shows model needs, the Dataset summary, and median animal size after each fit.
   - It exits nonzero on a failed check, or when `crop_to_box` finds no boxes.
4. Update the skill:
   - Step 2: the model config must have `details`.
   - Step 3: choose `data.fit` with the table below. Add rows for size and channels.
   - Step 4: run the report on a local copy or sample. A mismatch returns to step 3.
   - Handoff record: add `image_size` and `image_fit`, with a one-line reason.
5. Add the command to the training guide.

## Guidance text for the skill

| | `resize` | `crop_to_box` |
| --- | --- | --- |
| Model purpose | Find, count, or outline animals in a scene | Identify or describe one animal: identity, coat, ear tip |
| Choose when | Position or background matters, images are already cropped, or there are no boxes | Fine detail matters, the animal is a small part of the image, and boxes are reliable |
| At inference | Works on full images | Needs a detector to supply boxes first |
| Main risk | Small animals lose detail | A detector sees little background, so false positives rise |

- If animals fall under about 32 px after resizing, raise `image_size` first.
- For a detector, crop only when inference also runs on crops.
- If still unsure, use `resize`.

## Verification

- Each bad setting raises its own error.
- A contract test runs `check_image_fit` on every recipe in `conf/runs/`.
- Run the report on a small YOLO Dataset with each fit. Check the exit codes.
- **Whole feature:** report, then one CPU epoch, on mixed-size images with each fit.

[d-skill]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/.agents/skills/training-run/SKILL.md
[d-hand]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/.agents/skills/training-run/SKILL.md?plain=1#L29
[d-s2]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/.agents/skills/training-run/SKILL.md?plain=1#L96
[d-s3]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/.agents/skills/training-run/SKILL.md?plain=1#L137
[d-s4]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/.agents/skills/training-run/SKILL.md?plain=1#L165
[d-main]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/src/sightkit_learn/training/trainer.py#L459
[d-test]: https://github.com/matthewdmanning/feral-vision/blob/06b369b5cfe32594c19aa3094e4b7a53e324adb3/tests/test_config_contracts.py
[x-coco]: https://cocodataset.org/#detection-eval
