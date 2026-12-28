# Model configuration

## Purpose

Model configuration selects a reproducible model definition: architecture
source, identifier, location, input channels, and optional starting weights.

## Input channels

Every model config must set `details.in_channels`: 1 for gray images or 3 for
RGB. It is the channel count that every training image must have. Training and
preflight stop when it is missing. See
[Image channels](../../../docs/agents/data.md#image-channels).

## Weights

A value of `null` for weights means the selected source supplies its default
weights; check the source documentation for their location. If the source
provides no weights, the model initializes random weights.

## Ownership

Model source adapters own source-specific behavior and inspected output
metadata. Except for `details.in_channels`, do not copy that metadata by hand. The model-acquisition boundary
is defined in [the program flow](../../../docs/agents/program-flow.md).

During prep, the model-inspector MCP gathers provider information and saves
configuration, supported tasks, and provider metadata in the offline registry.
`get_model` returns that entry and its Hydra YAML. See the
[prep workflow](../../../docs/guide/quickstart.rst#model-inspector).
