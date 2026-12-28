# Model testing strategy

Status: agreed direction. Not implemented.

## Rule

Test the contract between our code and the model. Ask two questions:

1. Is the input the correct type, size, and dimensions?
2. Is the output the correct type, size, and dimensions?

Do not test accuracy, loss values, gradients, or the official libraries.

## How

Use a mock of the real model class (`unittest.mock.create_autospec`). No GPU,
download, or training is needed.

- **Input:** check what our code passes to the mock.
- **Output:** make the mock return the documented type and shape. Then check the
  type and shape of what our code returns.

The mock's output is our own assumption. Only a real model on a GPU can confirm
it. `feral-vision/scripts/runs/check_training_e2e.sh` does that for the detection
recipe. Run it only when the user asks.

## Contracts

B is batch size, C is classes, N is objects, and K is keypoints. H and W are
image height and width.

| Path | Model input | Model output |
| --- | --- | --- |
| `prediction_loss` | Tensor `(B, 3, H, W)` | Tensor `(B, C)` or `(B, C, H, W)`, or a mapping that holds it under `out` or `logits` |
| `model_loss` | List of B tensors `(3, H, W)`, and B target dictionaries: `boxes (N, 4)`, `labels (N,)`, `masks (N, H, W)`, `keypoints (N, K, 3)` | Dictionary of scalar loss tensors |
| `huggingface_loss` | Keywords: `pixel_values (B, 3, H, W)` and the task's labels | Object with a scalar `loss` |
| `ultralytics_loss` | Dictionary: `img (B, 3, H, W)` as float32 from 0 to 1, plus the task's labels | Loss tensor, and named or indexed terms |
| `detection_loss` | Tensor `(B, 3, H, W)`, scaled to 0 to 1 when the batch holds uint8 images | Native detection predictions |

Every path returns the same thing to the training loop: one scalar tensor, and a
dictionary of named tensors.

## Limits

- One test per path. Add a case only when the type or shape differs.
- Extend an existing test before adding a new one.
- Remove a test when a contract test already covers it.
