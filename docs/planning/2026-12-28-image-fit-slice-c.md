# Image fit, slice C: Resize, pad, and crop in training

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

`runs/detection` sets `image_size: 640`, but the built-in loader never uses it. Images of mixed sizes then fail in `collate_detection`, which stacks them. There is no way to crop to a box.

Tested at `041f61d` with one CPU epoch of `runs/detection`: four 160 × 160 images train, and four images of mixed sizes fail in `torch.stack`. This slice removes that blocker, listed in [ACTION_ITEMS.md][action].

Detection uses `pad`. It keeps animal shapes true, and matches how [Ultralytics prepares images][x-letterbox] for prediction.

## References

- Code: [`build_dataloader`][c-load], [`AnnotationDataset`][c-ds], [`DatasetSource`][c-io], [`collate_detection`][c-col], [`DataConfig`][c-schema], [`transforms.py`][c-tf]
- Existing recipe with its own resize: [`train/atrw_reid.yaml`][c-atrw]
- Rules: [Training architecture][c-train] prefers TorchVision over custom code; [task table][c-tasks]
- Tests: [`test_dataset_loading.py`][c-test1], [`test_training_configuration.py`][c-test2]
- External: [TorchVision v2 transforms][x-tv], [writing custom v2 transforms][x-tvcustom]

## Work

1. Add the contract 3 settings to `DataConfig`.
2. Add `crop_window`: join the boxes, add the margin, grow to a square, and keep it inside the image.
3. Add `FitImage`. `make_params` picks the window. `F.resized_crop` moves the image, boxes, and masks.
   - Without boxes, `crop_to_box` resizes the whole image.
   - For `pad`, `make_params` computes the scaled size and the border on each side. `F.resize` and `F.pad` then move the image and boxes.
   - Fill with 114 for 8-bit images, as Ultralytics does. Use the same share of the range for other types.
4. Give `AnnotationDataset` and its streaming twin an optional joint `transforms(image, annotations)`.
   - A small adapter turns `BBoxAnnotation` and `MaskAnnotation` into TorchVision types and back.
   - Boxes stay normalized YOLO values for `collate_detection`.
5. Add `BoxCropDataset`: one `(crop, class_id)` per box, for classification.
6. Give `DatasetSource` an `ImageReadMode` argument, default `UNCHANGED`, and a method that loads annotations only.
7. In the built-in loader branch of `build_dataloader`:
   - apply `data.fit`, following the task rule in contract 3;
   - read gray for `in_channels` 1 and RGB for 3; otherwise leave channels unchanged.
8. Set `fit: pad` in `conf/data/coco_animals_augmented.yaml`, next to `image_size`, and in its copy under `src/templates/`. Only `runs/detection` uses this file.
9. Leave `atrw_reid.yaml` as it is. Its images are already cropped and have no boxes.
10. Update the training and dataset guides, `docs/agents/{training,data}.md`, and `conf/data/README.md`.
    - Say that inference must use the same fit as training.
11. Remove the "Give `detection` images of one size" item from `ACTION_ITEMS.md`.

**Already tested:** a custom v2 transform moves the image, box, and mask together and leaves labels alone. `ImageReadMode.RGB` handles gray and RGBA, and keeps 16-bit depth.

## Verification

- `crop_window`: edge box, several boxes, a box wider than the image is tall, and zero margin.
- `FitImage`: known boxes land at known coordinates. Masks keep their class values.
- `pad`: wide and tall images keep their shape, the border is centered and gray, and boxes shift with it. A mask raises `ValueError`.
- `runs/detection` composes with `data.fit` set to `pad`. Other recipes keep `resize`.
- Mixed-size and mixed-channel YOLO images form one batch at `image_size`.
- Classification crops give one sample per box with the right label.
- One CPU epoch of a small local classifier with `crop_to_box`.
- One CPU epoch of `runs/detection` on mixed-size images with each fit. Override `model.architecture.id=yolo11n.yaml`, so nothing downloads.

[action]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/ACTION_ITEMS.md
[c-load]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/training/trainer.py#L403
[c-ds]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/dataset.py#L14
[c-io]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/io_utils.py#L109
[c-col]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/training/detection.py#L25
[c-schema]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/config/schema.py#L25
[c-tf]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/transforms.py
[c-atrw]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/feral-vision/conf/train/atrw_reid.yaml
[c-train]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/docs/agents/training.md
[c-tasks]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/docs/agents/training.md#hydra-selects-common-task-execution
[c-test1]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/tests/test_dataset_loading.py
[c-test2]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/tests/test_training_configuration.py
[x-tv]: https://docs.pytorch.org/vision/stable/transforms.html
[x-letterbox]: https://github.com/ultralytics/ultralytics/blob/v8.4.188/docs/en/guides/preprocessing-annotated-data.md
[x-tvcustom]: https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_custom_transforms.html
