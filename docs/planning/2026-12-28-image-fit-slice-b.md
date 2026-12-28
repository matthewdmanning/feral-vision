# Image fit, slice B: image measurements and repeatable augmentation

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

Conforming data to a model needs two things that are missing:

- **Image measurements.** Nothing reports image sizes, channels, or box sizes. The agent needs them to choose a fit.
- **Repeatable augmentation.** The same Hydra config does not give the same images:
  - [`run_augment_stage`][b-stage] ignores `augmentation.seed`.
  - [`materialize_detection_variant`][b-variant] seeds by list position. Adding one image changes every later image.

## References

- Layouts: [Data and ingestion][b-data] (YOLO `.txt`, COCO JSON, class folders)
- Code: [`BBoxAnnotation`][b-ann] reads YOLO labels; [`IMAGE_SUFFIXES`][b-acq] lists image types
- Changed code: [`augmentations.py`][b-stage]; tests in [`test_augmentations.py`][b-test]
- Sample data: [`tests/fixtures/`][b-fix]
- External: [Pillow `Image.open`][x-pil] reads the header without decoding pixels

## Work

### Part 1: image measurements

1. Add `data/image_measurements.py` with the contract 2 API.
2. Read size and channels with Pillow headers only. Search `images/` recursively.
   - Count channels from the stored mode. Count a palette image as 3.
3. Find boxes in this order:
   - `annotations/<image name>.txt`, as in the training loader, through `BBoxAnnotation`, scaled to pixels;
   - `annotations/instances.json`, whose boxes are pixel `x, y, width, height`;
   - otherwise none, as for class folders such as ATRW.
4. The summary reports:
   - image count, and min, median, and max height and width;
   - image count per channel count;
   - images with boxes, boxes per image, and median box short side in pixels;
   - median share of the image that boxes cover.
5. Add the module to `docs/api/data.rst`.

### Part 2: repeatable augmentation

1. Seed each image in both functions from the configured seed and the image's path.
   - This gives different images than before for the same settings. Say so in the commit message.
2. Say in `docs/agents/data.md` that image measurements and fitting only conform data to a model, and which existing tools record changes ([contract 5](2026-12-28-image-fit-contracts.md#contract-5-recorded-changes-existing-tools)).

## Verification

- Mixed sizes, plus gray, RGB, RGBA, and palette files.
- The same boxes in YOLO and COCO form give equal measurements.
- A class-folder Dataset gives measurements with no boxes.
- `json.dumps` accepts the summary.
- Two runs of each augmentation function give the same files. Adding an image leaves the other output files unchanged.

**Already tested:** with Albumentations 2.0.8, seeds from the image path repeat exactly, and adding an image leaves the others unchanged.

[b-data]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/data.md
[b-ann]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/annotations.py#L70
[b-acq]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/acquisition.py
[b-stage]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/augmentations.py#L516
[b-variant]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/augmentations.py#L560
[b-test]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/tests/test_augmentations.py
[b-fix]: https://github.com/matthewdmanning/feral-vision/tree/0788e030394285ef053a6fc64101852c24235f8d/tests/fixtures
[x-pil]: https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open
