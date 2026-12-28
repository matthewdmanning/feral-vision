# Data configuration

## Purpose

Data configuration selects the dataset source and parameters needed to resolve
the canonical dataset layout.

## Selection

Choose a semantic dataset variant as part of a reproducible Run Recipe.

## Image size and fit

The built-in training loader makes every image `image_size` × `image_size`.
`fit` selects how:

| `fit` | Result |
| --- | --- |
| `resize` (default) | Stretches the whole image. |
| `pad` | Keeps the image shape and adds a gray border. Border pixels of a mask are 255. |
| `crop_to_box` | Cuts out the boxes with a `crop_margin` border, then resizes the cut. |

A recipe that sets `train.dataloader` supplies its own transforms, so the loader
ignores these settings. Inference must use the same fit as training. See
[Image size and fit](../../../docs/guide/training.rst).

## Ownership

Hydra owns configuration values and DVC owns data artifacts. The data-flow and
tooling boundary are defined in [the program flow](../../../docs/agents/program-flow.md); the
project vocabulary is in [the glossary](../../../docs/domain/glossary.md).
