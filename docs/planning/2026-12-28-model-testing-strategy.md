# Model testing strategy

Status: proposal. Nothing here is implemented.

## Goal

Check one thing: each model we use runs through our code.

Trust the official libraries. They already test their own models, losses,
gradients, checkpoints, and loading. Do not repeat those tests.

## The test

Write one parametrized test. For each model, use our own configuration to:

1. build the model;
2. run one training step on one small batch of 2D images;
3. run one prediction.

The test passes if all three steps finish without an error. It does not check
output values, gradients, or accuracy.

## Models

| Model | Why |
| --- | --- |
| `net` | Our local model |
| `yolo11n` | Detection recipes |
| `yolo11n_seg` | Segmentation recipes |
| `yolo11n_cls` | Classification recipes |
| One small Hugging Face model | Covers that source |
| One small TorchVision model | Covers that source |

- Use random weights, so nothing downloads. For YOLO, use the official
  architecture file, such as `yolo11n.yaml`, in place of `yolo11n.pt`.
- Skip `yolo11m_seg` and `yolo11x_seg`. They run the same code as `yolo11n_seg`.
- When a recipe adds a new kind of model, add one row.

## When it runs

- **Every CI run:** the test above, on a CPU.
- **User only (`as_needed`):** the same three steps with the real pretrained
  weights.

## What to remove

Remove tests that use a mocked model to check calls into an official library.
The new test runs that code for real. They are in:

- `tests/test_training_configuration.py`
- `tests/test_training_execution.py`
- `tests/test_source_adapters.py`

Keep tests of our own logic, such as configuration choices, error messages,
batch building, and best-checkpoint selection.
