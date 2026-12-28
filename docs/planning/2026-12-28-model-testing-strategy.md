# Model testing strategy

Status: agreed direction. It needs no new tests.

## Rule

Our production models run on a GPU. Agent sessions and GitHub checks have no GPU,
so they do not run production models. Trust the official libraries to test their
own models.

## Where each check happens

| Where | What runs |
| --- | --- |
| GitHub checks | Our own logic, with mocked models |
| Cloud GPU | The real detection model, through `feral-vision/scripts/runs/check_training_e2e.sh` |

## Mocked models

- Mock the model with `unittest.mock.create_autospec` against the real class.
- Use mocks to test our own logic: which model, loss, and options the
  configuration selects, and how the training loop handles the results.
- A mocked test does not show that the real model runs. Only the GPU check does.

## GPU check

The check trains the `runs/detection` recipe. It does not cover segmentation or
classification models.

Run it only when the user asks, because it costs money. It is most useful after a
change to a model, a loss, the training image, or a library version.
