# Image fit, slice A: Model input requirements

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

The model inspector already records `in_channels`, `input_size`, and `min_input_size`. Three gaps remain:

- It cannot say whether another size works, or which multiples are valid.
- It has no size for Ultralytics, nor for Hugging Face models without `image_size`.
- No file in `conf/model/` stores these facts.

## References

- Code: [`ArchitectureDetails`][a-schema], [`architecture.py`][a-arch], `_config_details` (`HFAdapter.py` line 164, in [sources][a-hf]), [`_vision_details` (TorchVision)][a-hub], [Ultralytics `inspect`][a-ul]
- Local models: [`_local_details` in the MCP server][a-mcp]
- Docs: [`details` in configuration.md][a-conf], [inspector guide][a-guide]
- Tests: [`test_architecture.py`][a-test]
- External: [PyTorch meta device][x-meta], [Transformers image processors][x-hfproc], [Ultralytics settings][x-ulcfg]

## Work

1. Add the contract 1 fields and `check_image_size`.
2. Add a meta-device probe: run the model at `input_size`, then at double.
   - Both pass: `fixed_input_size` is false. Only the first passes: true. The first fails: unknown.
   - Use it for TorchVision, Hugging Face, and local models with a known `input_size`.
3. Hugging Face: without `image_size`, read `preprocessor_config.json`.
   - Prefer `crop_size`, then `size`. Leave it unknown when only a longest-edge range is given.
4. Ultralytics: use 224 for classification, and the library's `imgsz` (640) for detect, segment, and pose.
   - Read `size_divisor` from `.stride` on a nano-scale build of the YAML. Omit it when it is 1.
5. Complete `details` in each `conf/model/*.yaml` by hand from `inspect_model` output. `in_channels` is already there (#120).
   - `save_model` would drop comments and `${train.num_classes}`.
6. Update the docs above and `_CONFIG_HEADER` in [`offline_registry.py`][a-reg].

**Already tested:** ViT is fixed. ResNet, Swin, and DeepLab are flexible. Faster R-CNN cannot run on the meta device. YOLO11n has stride 32, and its classifier 1.

## Verification

- The size probe, with a mocked model: accepting both sizes gives flexible, rejecting the second gives fixed, and rejecting the first gives unknown.
- The probe passes an input of the right shape and type, on the meta device.
- Divisor 32 for YOLO detection. Update the exact values in `test_ultralytics_details_come_from_architecture_yaml`.
- `check_image_size`: one case per rule, and a pass when `details` is `None`.
- Every model config still composes, and has `input_size`. A test for `in_channels` already exists (#120).

[a-schema]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/config/schema.py#L74
[a-arch]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/models/architecture.py#L57
[a-hf]: https://github.com/matthewdmanning/feral-vision/tree/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/models/sources
[a-hub]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/models/sources/TorchHubAdapter.py#L67
[a-ul]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/models/sources/UltralyticsAdapter.py#L204
[a-mcp]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/mcp/server/main.py#L258
[a-conf]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/configuration.md?plain=1#L28
[a-guide]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/guide/quickstart.rst?plain=1#L110
[a-test]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/tests/test_architecture.py#L63
[a-reg]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/models/offline_registry.py#L68
[x-meta]: https://docs.pytorch.org/docs/stable/meta.html
[x-hfproc]: https://huggingface.co/docs/transformers/main_classes/image_processor
[x-ulcfg]: https://docs.ultralytics.com/usage/cfg/
