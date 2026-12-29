# Model configuration

## Purpose

Model configuration selects a reproducible model definition: architecture
source, identifier, location, input channels, and optional starting weights.

## Input channels

Every model config must set `details.in_channels`: 1 for gray images or 3 for
RGB. It is the channel count that every training image must have. Training and
preflight stop when it is missing. See
[Image channels](../../../docs/agents/data.md#image-channels).

## Input size

The other `details` fields are optional. Record only what the provider documents,
and add the doc's link to `read_from`. For a class defined in code, read its
comments, its input layer, and any later layer that fixes the size, and add its
import path. Never find a value by trying sizes. Preflight blocks a recipe whose
`data.image_size` breaks these facts.

| Field | Meaning |
| --- | --- |
| `input_size` | `[height, width]` that the weights expect |
| `min_input_size` | smallest `[height, width]` |
| `size_divisor` | each side must be a multiple of it |
| `fixed_input_size` | `true`: only `input_size` is accepted |
| `image_mean`, `image_std` | one value for each channel, for pixels from 0 to 1. The built-in loader normalizes classification crops with them. Leave them out for a model that normalizes its own input |

The size, channel, and value-range rules of each model family, with sources,
are in [Image input requirements](../../../docs/external_refs/image_input_requirements.md).

Copy them from the model inspector's `inspect_model` output by hand:
`save_model` drops comments and interpolations such as `${train.num_classes}`.

## Choosing an Ultralytics model

[Ultralytics YOLO model families](../../../docs/external_refs/ultralytics_yolo_models.md)
compares YOLOv8, YOLO11 and YOLO26 and the YOLOv8 architecture variants, with
their strengths and weaknesses from the official docs.

## Weights

A value of `null` for weights means the selected source supplies its default
weights; check the source documentation for their location. If the source
provides no weights, the model initializes random weights.

## Ownership

Model source adapters own source-specific behavior and inspected output
metadata. Outside `details`, do not copy that metadata by hand. The
model-acquisition boundary is defined in [the program flow](../../../docs/agents/program-flow.md).

During prep, the model-inspector MCP gathers provider information and saves
configuration, supported tasks, and provider metadata in the offline registry.
`get_model` returns that entry and its Hydra YAML. See the
[prep workflow](../../../docs/guide/quickstart.rst#model-inspector).
