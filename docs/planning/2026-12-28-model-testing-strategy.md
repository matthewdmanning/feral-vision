# Model testing strategy

Status: proposal. Nothing here is implemented, and no run times were measured.

## Goal

Prove that our code works with real models from each source, on a CPU, with no
downloads. Upstream libraries already test their own models. We test the places
where our code meets theirs.

## Principles

1. **Use real, tiny models.** Build them from a small configuration with random
   weights. Transformers, TorchVision, and Ultralytics all test this way.
2. **Mock only the network.** Never mock the model, its head, or its loss.
3. **Test our seams, not upstream.** Our seams are adapters, loss paths,
   collation, the training loop, and publication.
4. **Compare two results from the same run.** Avoid stored numbers. PyTorch does
   not promise equal results across versions or platforms.
5. **Give each behavior one test, at the cheapest level that can catch a break.**

## What is wrong today

| Area | Current state | Risk |
| --- | --- | --- |
| Ultralytics detection | Tiny real model, through the adapter | None. This is the pattern to copy. |
| Ultralytics classify, segment, pose heads | Mocked model and constructor | A broken head rebuild still passes. |
| Hugging Face loading | `from_pretrained` is mocked | Loading and head sizing never run. |
| Torch Hub loading | `torch.hub.load` is mocked | Loading never runs. |
| Loss paths in `test_training_configuration.py` | 15 mocked model cases, plus a named-terms test | Upstream loss inputs and outputs are assumed. |
| R-CNN losses in `test_training_execution.py` | Mocked models | Same. |
| Box training in `test_trainer.py` | Checks only that some weight changed | Training in the wrong direction still passes. |

**Mocks already hide one limit.** The Hugging Face pose test passes with a mock
of the generic model class. Transformers has two pose model families:

- ViTPose cannot train. It raises `NotImplementedError("Training is not yet
  supported")` when it receives labels
  ([source](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/vitpose/modeling_vitpose.py#L250-L252)).
- Sapiens2 can train. It computes a heatmap loss
  ([source](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/sapiens2/modeling_sapiens2.py#L1197-L1199)).

The mocked test shows neither fact.

## Tiny models

Build one per source and task. Keep them in `tests/conftest.py` as function-scoped
factories, because training changes a model. Seed each build inside
`torch.random.fork_rng`, as `native_detector` does now.

| Source | How to build | How to load |
| --- | --- | --- |
| Ultralytics | Small architecture YAML in `tmp_path` | `UltralyticsAdapter`, with the YAML as `architecture.id` |
| Hugging Face | Small config, then `save_pretrained(tmp_path)` | `HFAdapter`, with `weights.location` set to that folder and its files listed in `weights.id` |
| Torch Hub | Small `hubconf.py` in `tmp_path` | `TorchHubAdapter`, with `source: local` in `architecture.kwargs` |
| TorchVision detectors | `FasterRCNN`, `MaskRCNN`, or `KeypointRCNN` with a tiny backbone and small `min_size` | Built directly |

Rules:

- Use 2D images, 32x32 where the model allows it, and a batch of two.
- Aim for two layers and well under one million parameters.
- For TorchVision builder functions, pass both `weights=None` and
  `weights_backbone=None`. Some builders download a backbone by default.
- Do not use the meta device to test values. `assert_close` skips values there.
  Keep it for parameter counts and device binding.

## The tests

### 1. Adapter contract

One test per source. Load the tiny model through its adapter, then check:

- the model class matches the task;
- the head has the configured number of classes or keypoints;
- backbone weights equal the source weights after a head rebuild;
- a forward pass returns the expected output shape.

For Ultralytics, run this for classify, segment, and pose. Detection has only the
backbone-weight check to add.

### 2. Loss-path contract

One parametrized test. Each case uses a real tiny model and real targets, made
into a batch by our collator where one applies.

| Loss path | Cases |
| --- | --- |
| `prediction_loss` | classification; segmentation with an auxiliary head |
| `model_loss` | Faster R-CNN, Mask R-CNN, Keypoint R-CNN |
| `huggingface_loss` | classification, detection, semantic and instance segmentation, pose (Sapiens2) |
| `ultralytics_loss` | classification, segmentation, pose |
| `detection_loss` | exists; keep |

Each case checks that:

- the total loss is a finite scalar;
- the total agrees with the reported terms, where the provider defines that sum;
- every trainable parameter gets a finite gradient. List any exception by name.

Panoptic segmentation shares the instance path. It needs only a check that the
right model class is selected.

### 3. Training loop

- **It learns.** Train a tiny model on one fixed batch. The final loss must be
  well below the first. Set the step count and limit from a measured run. This
  replaces the three box-training cases.
- **The best checkpoint is correct.** Reload it and compare predictions with the
  model at its best epoch, using `torch.testing.assert_close`.
- **Selection logic.** Keep the current scheduler, monitor, and history tests.
  They are fast and use real layers.

### 4. Publication and inference

Keep the current MLflow round trips. They already use real models and compare
real outputs.

### 5. Custom losses

Add one `torch.autograd.gradcheck` test for `segmentation_loss`, with small
float64 inputs. This is our own math, so no upstream test covers it. Leave
distillation out; it is a future feature.

### 6. Real pretrained weights

Add one `as_needed` test for the weights the active recipes use. Load them
through the adapter and predict on one fixture image. Only the user runs it.

## When each test runs

| Group | Contents | Where |
| --- | --- | --- |
| Default | Sections 1 to 5: CPU, offline, tiny models | Every CI run |
| `as_needed` | Section 6, and any test taking several seconds | User only |
| `future` | Unsupported features | Never |

No nightly job and no GPU job. This keeps the current rule that `as_needed`
tests are user-only. A GPU problem appears first in a cloud run, so keep that
check in the cloud preflight.

## Settings

- Set `HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=true`, and `YOLO_AUTOINSTALL=false` in the
  CI test step. An accidental download then fails fast. Some Hugging Face adapter
  tests exercise the Hub client, so check them against offline mode first.
- Turn on `strict_markers`, so a misspelled marker fails.
- Remove `not gpu` and `not slow` from the test commands. No test uses them.
- Keep `OMP_NUM_THREADS=1` and `-n auto --dist worksteal`. Both match upstream
  advice.
- Restore random state after each test with one autouse fixture, as TorchVision
  does.

## Do not add

- **Batch-equivalence, determinism, and export tests for upstream models.** Their
  own suites cover these.
- **Frozen-layer tests.** The library has no freezing feature.
- **Resume tests.** The trainer saves weights only, so it cannot resume.
- **Mixed-precision tests.** The trainer does not support it.
- **Stored output numbers.** They break on upgrades without showing a bug.
- **Accuracy targets.** Those belong to evaluation of real runs.

## Order of work

1. Add the tiny-model factories and the adapter contract. Remove the adapter
   mocks they replace.
2. Add the loss-path contract. Remove the mocked cases in
   `test_training_configuration.py` and `test_training_execution.py`. Keep a check
   that Hydra selects each path.
3. Add the learning and checkpoint tests. Remove the box-training cases.
4. Add the gradient check and the settings.
5. Update `docs/agents/testing.md` with the principles and tiny-model rules.

Measure with `--durations=20` before and after each step. Move or shrink any
model test that takes more than about two seconds.

## Pose training with ViTPose

No code change is needed. ViTPose already fails with a clear error. State in the
training guide that Hugging Face pose training needs a Sapiens2 model.

## Sources

Read at the versions locked in `uv.lock`. "Suite" marks a library's own practice,
not published advice.

- PyTorch 2.12.1:
  [assert_close](https://github.com/pytorch/pytorch/blob/v2.12.1/torch/testing/_comparison.py),
  [gradcheck](https://github.com/pytorch/pytorch/blob/v2.12.1/torch/autograd/gradcheck.py),
  [reproducibility](https://github.com/pytorch/pytorch/blob/v2.12.1/docs/source/notes/randomness.rst),
  [meta device](https://github.com/pytorch/pytorch/blob/v2.12.1/docs/source/meta.md),
  [thread counts](https://github.com/pytorch/pytorch/blob/v2.12.1/docs/source/notes/multiprocessing.rst),
  [local Hub source](https://github.com/pytorch/pytorch/blob/v2.12.1/torch/hub.py)
- TorchVision 0.27.1:
  [random weights](https://github.com/pytorch/vision/blob/v0.27.1/docs/source/models.rst),
  [model tests](https://github.com/pytorch/vision/blob/v0.27.1/test/test_models.py) (suite),
  [random-state fixture](https://github.com/pytorch/vision/blob/v0.27.1/test/conftest.py) (suite)
- Transformers 5.20.2:
  [testing guide](https://github.com/huggingface/transformers/blob/v5.20.2/docs/source/en/testing.md),
  [common model tests](https://github.com/huggingface/transformers/blob/v5.20.2/tests/test_modeling_common.py) (suite),
  [overfit test](https://github.com/huggingface/transformers/blob/v5.20.2/tests/test_training_mixin.py) (suite)
- Ultralytics 8.4.184:
  [model tests](https://github.com/ultralytics/ultralytics/blob/v8.4.184/tests/test_python.py) (suite),
  [CI](https://github.com/ultralytics/ultralytics/blob/v8.4.184/.github/workflows/ci.yml) (suite)
- Hugging Face Hub 2.3.0:
  [offline mode](https://github.com/huggingface/huggingface_hub/blob/v2.3.0/docs/source/en/package_reference/environment_variables.md)
- pytest 9.1.1:
  [fixtures](https://github.com/pytest-dev/pytest/blob/9.1.1/doc/en/how-to/fixtures.rst),
  [strict markers](https://github.com/pytest-dev/pytest/blob/9.1.1/doc/en/reference/reference.rst);
  xdist 3.8.0:
  [distribution](https://github.com/pytest-dev/pytest-xdist/blob/v3.8.0/docs/distribution.rst)

The gradient check on every parameter is our own rule. No library suite we read
does exactly that.
