# Image fit, slice D: Fit check and agent guidance

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

A, B, and C supply facts and actions. This slice joins them. It stops bad settings before a paid GPU run, and tells the workflow agent how to choose. The [`training-run` skill][d-skill] replaced test runs with config checks, so the check must run without a GPU.

Training also sets no random seed today, so two runs of one recipe differ:

- New model weights are random. The training loader shuffles in a random order.
- `augmentation.seed` exists, but `TrainConfig` has no seed.

Build the work in two commits. Part 1 needs no other slice, so it can be built first.

## References

- Skill: [step 2][d-s2], [step 3 table][d-s3], [step 4][d-s4], [handoff record][d-hand]
- Command pattern to copy: [`training.trainer.main`][d-main]
- Contract test to extend: [`test_config_contracts.py`][d-test]
- Load the `writing-for-agents` skill before editing the skill file.
- Seeds: [project rule](../agents/project_instructions.md#random-seeds), and PyTorch's [reproducibility notes][x-seed]
- External: [COCO size classes][x-coco] ("small" is under 32 × 32 px)

## Work

### Part 1: training seed

1. Add `train.seed` and `training/seeding.py` (contract 6). Write `seed: 0` in each `conf/train/*.yaml`, so that it is easy to see and change.
2. Call `seed_everything(cfg.train.seed)` first in `build_trainer`.
3. In `build_dataloader`, pass `loader_generator(cfg.train.seed)` to both the built-in loader and a custom `train.dataloader`.
   - Give `instantiate_dataloader` an optional `generator`, handled like its `collate_fn`: a loader that sets its own keeps it. Inference passes none.
4. Seed the random images in `tests/test_trainer.py`, which have no seed today.
5. Describe `train.seed` in the training guide and `docs/agents/configuration.md`. Say that equal seeds do not promise equal results on another GPU or PyTorch version.

**Already tested:** with a seeded generator, two loaders give the same order and the same random numbers, with 0 or 2 workers. The order stays the same when other code draws random numbers. The installed PyTorch also seeds NumPy and Python in each worker. It does not seed Albumentations: each worker copies the `Compose` state, so workers and epochs repeat augmentations. Seed each image with `seed_augmentation_pipeline(pipeline, train.seed, epoch, path)` (#128).

### Part 2: fit check

1. Add `check_image_fit(cfg)` (contract 4). It raises when:
   - `check_image_size` fails;
   - `required_image_channels` fails (#120). Call it here; do not repeat its rule;
   - `pad` or `crop_to_box` is set, but a custom `train.dataloader` has no `FitImage`;
   - `pad` is set for `semantic_segmentation`, and the loss does not ignore `MASK_FILL` (`train.loss_fn.ignore_index`).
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
   - Handoff record: add `image_size`, `image_fit`, and `seed`. Give a one-line reason for the fit.
5. Add the command to the training guide.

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
- The `atrw_reid` recipe passes.
- `build_dataloader` gives the same image order twice for one seed, for the built-in and a custom loader. Another seed gives another order. Use small images and no model.
- With a mocked `model_builder`, `torch.initial_seed()` equals `train.seed` when the model is built.
- Every recipe in `conf/runs/` composes with an integer `train.seed`, and `null` is rejected. The logged resolved config holds the seed.
- **Whole feature:** a test runs the report, then loads one batch, on mixed-size images with each fit. It checks the batch's type and shape.

[d-skill]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md
[d-hand]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L29
[d-s2]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L96
[d-s3]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L137
[d-s4]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/.agents/skills/training-run/SKILL.md?plain=1#L165
[d-main]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/training/trainer.py#L463
[d-test]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/tests/test_config_contracts.py
[x-seed]: https://docs.pytorch.org/docs/stable/notes/randomness.html
[x-coco]: https://cocodataset.org/#detection-eval
