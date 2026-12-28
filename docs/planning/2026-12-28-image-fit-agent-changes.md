# Image fit: changes made by each agent

This is the state on 2026-12-28. It covers three subagents of the image-fit session, and the pull requests of a second, separate agent.

| Agent | Work | Where it is now |
| --- | --- | --- |
| Subagent 1 | [Resize, pad, and crop in training](#subagent-1-resize-pad-and-crop-in-training) | On `main`, through #118 |
| Subagent 2 | [Model input size detection](#subagent-2-model-input-size-detection) | Branch `feat-model-input-size-detection`, no PR |
| Subagent 3 | [Training seed](#subagent-3-training-seed), and a review of slice B | Branch `feat-recorded-training-seed`, no PR |
| Separate agent | [Channels, label files, and Albumentations](#separate-agent-pull-requests-120-121-and-122) | On `main`: #120 and #121 were merged into #118 |

The image-fit session itself wrote #123, the plans in #124, and the later commits of #118. They are not listed here.

## Subagent 1: resize, pad, and crop in training

Slice C, commit `37038e9` in #118.

**Problem:** the training loader ignored `data.image_size`. A batch with images of different sizes stopped training.

**Added**

- `data.fit`, which makes every training image one size:
  - `resize` stretches the image to a square. This is the default.
  - `pad` keeps the image's shape and fills the rest with gray.
  - `crop_to_box` cuts out the labeled boxes.
- `data.crop_margin`, the border kept around a box. The default is 0.1 of the box size.
- `crop_window` and `FitImage` in `data/transforms.py`. Boxes and masks move with the image.
- `BoxCropDataset`. For classification, `crop_to_box` gives one training image for each box.
- `tests/test_image_fit.py`.

**Changed**

- `runs/detection` uses `pad`, set in `conf/data/coco_animals_augmented.yaml`.
- The loader reads images as gray or RGB when the model's channel count is known.
- Both `conf/data/` copies, the training and data guides, and `ACTION_ITEMS.md`.

The separate agent later rewrote the TorchVision part of this work with Albumentations, in #120.

## Subagent 2: model input size detection

Slice A, commits `113b5ee` and `794f0c7`.

**Problem:** nothing recorded which image sizes a model accepts.

**Added**

- Two facts in `model.details`:
  - `size_divisor`: each image side must be a multiple of this number.
  - `fixed_input_size`: true when the model accepts only its `input_size`.
- `check_image_size`, which raises an error when an image size breaks a recorded fact. Training does not call it yet.
- `input_size_details`, which runs a model without weights at its own size and at double that size. This shows whether other sizes work.

**Changed**

- The model inspector finds sizes for more models:
  - Hugging Face: from `preprocessor_config.json`, when the model config has no size.
  - Ultralytics: from the library's defaults, and the stride of a small model built without weights.
  - Local models: from the `input_size` in their Hydra config.
- Every model config now holds its size facts, in both `conf/model/` copies:

  | Config | `input_size` | Other fact |
  | --- | --- | --- |
  | YOLO detection and segmentation | 640 × 640 | `size_divisor: 32` |
  | `yolo11n_cls` | 224 × 224 | none |
  | `net` | 32 × 32 | `fixed_input_size: true` |

- `docs/agents/configuration.md`, the quickstart guide, and three test files.

**Known gaps**

- The smallest size (`min_input_size`) is unknown for every model config.
- TorchVision RegNet models still cannot be inspected. This is an older problem.

## Subagent 3: training seed

Slice D part 1, commit `ccfd990`.

**Problem:** training set no random seed, so two runs of one recipe differed.

**Added**

- `train.seed`, 0 by default. MLflow records it with the resolved config.
- `training/seeding.py`, with `seed_everything` and `loader_generator`.
- Tests that one seed gives the same image order twice, and that another seed does not.

**Changed**

- `build_trainer` seeds Python, NumPy, and PyTorch before it builds the model.
- The built-in loader and a custom `train.dataloader` both get a seeded generator. A loader that sets its own keeps it.
- Each `conf/train/` recipe shows `seed: 0`.
- The training guide, `docs/agents/configuration.md`, and `docs/agents/training.md`.

**Effect on users**

- Repeated runs now start with the same new weights and image order. Results can still differ on another GPU or PyTorch version.
- A config that does not use `train_schema` must set `train.seed`.

**Review of slice B**

This subagent also reviewed slice B, and changed no code for it. It posted [12 findings on #115](https://github.com/matthewdmanning/feral-vision/pull/115#issuecomment-8155374111). The description of #123 lists what became of each one.

## Separate agent: pull requests #120, #121, and #122

This agent ran in its own session, on branch `dev/elegant-albattani-wxennh`. Its pull requests targeted #118, not `main`.

### #120: channels, label files, and Albumentations (merged)

**Image channels**, commit `3a87e9b`

- Every model config must set `details.in_channels`.
- The loader converts each image to that channel count. It stops when the count is missing, or is not 1 or 3.
- Both preflight scripts block a recipe without a valid count.
- WebP and GIF images can now be read as gray.
- The rules are in a new file, `config/requirements.py`.

**Label files**, commit `4c2b057`

- The loader opens only the label types that the task uses. Before, a mask next to a box file stopped detection training. Closes #119.
- Preflight blocks an image that has two label files of one used type. It warns about other extra files.

**Image fit**, commit `9a09e58`

- `FitImage` and `AnnotationTransform` use Albumentations instead of TorchVision.
- `pad` gives the same pixels as Ultralytics' `LetterBox`. It also works with masks, whose border is 255.
- A box without a size, or past the image edge, raises an error that names its label file.

**Tests**, commit `afba8f3`

- Library functions replace hand-written test helpers.

### #121: boxes at the image edge (merged)

Commit `534fd21`.

- `materialize_detection_variant` no longer rejects valid boxes that touch the image edge. Rounding had put them slightly past it.
- It reads labels with `BBoxAnnotation`, and no longer has its own reader.
- `BBoxAnnotation` skips blank rows.

### #122: one test fix (closed, not merged)

- It moved a `fits.pop()` call out of an `assert` in `tests/test_config_contracts.py`, for the CodeQL check.
- #118 already had an equal fix, commit `57ff827`.
