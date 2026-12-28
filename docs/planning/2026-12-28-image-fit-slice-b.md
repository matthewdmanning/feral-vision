# Image fit, slice B: Dataset image facts and change records

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

Two things are missing for a Dataset:

- **Facts.** Nothing reports image sizes, channels, or box sizes. The agent needs them to choose a fit.
- **Change records.** Nothing records how saved images were changed:
  - [`run_augment_stage`][b-stage] ignores `augmentation.seed`, so two runs give different images.
  - [`materialize_detection_variant`][b-variant] seeds by list position. Adding one image changes the edits of every later image.
  - Manual edits leave no trace.

Build the two parts as separate commits. Part 1 stays fast because it reads only headers. Part 2 reads whole files to hash them.

## References

- Layouts: [Data and ingestion][b-data] (YOLO `.txt`, COCO JSON, class folders)
- Code: [`BBoxAnnotation`][b-ann] reads YOLO labels; [`IMAGE_SUFFIXES`][b-acq] lists image types
- Changed code: [`augmentations.py`][b-stage]; tests in [`test_augmentations.py`][b-test]
- Earlier design for Dataset Variants: [recipe-first reassessment][b-design], and its [replay test][b-replay]
- Sample data: [`tests/fixtures/`][b-fix]
- External: [Pillow `Image.open`][x-pil] reads the header without decoding pixels

## Work

### Part 1: facts

1. Add `data/image_facts.py` with the contract 2 API.
2. Read size and channels with Pillow headers only. Search `images/` recursively.
   - Count channels from the stored mode. Count a palette image as 3.
3. Find boxes in this order:
   - `annotations/<same relative path>.txt`, through `BBoxAnnotation`, scaled to pixels;
   - `annotations/instances.json`, whose boxes are pixel `x, y, width, height`;
   - otherwise none, as for class folders such as ATRW.
4. The summary reports:
   - image count, and min, median, and max height and width;
   - image count per channel count;
   - images with boxes, boxes per image, and median box short side in pixels;
   - median share of the image that boxes cover.
5. Add the module to `docs/api/data.rst`.

### Part 2: change records

1. Add `data/image_changes.py` with the contract 5 API.
2. Add its commands:

   ```bash
   uv run --frozen python -m sightkit_learn.data.image_changes record <root> <image> <edited file>
   uv run --frozen python -m sightkit_learn.data.image_changes check <root>
   ```

   - `record` keeps the original, puts the edited file in its place, and adds the record.
   - If the image has an annotation file, `record` needs `--annotation <edited file>` or `--annotation-unchanged`.
   - `--steps <file.json>` stores the exact steps from the editing tool.
3. Seed `run_augment_stage` and `materialize_detection_variant` with `image_seed`. Each writes one program record, which includes the seed, to its output Dataset.
   - The seed change gives different images than before for the same settings. Say so in the commit message.
4. Describe the rule and the commands in `docs/agents/data.md`. Add the module to `docs/api/data.rst`.

## Verification

- Mixed sizes, plus gray, RGB, RGBA, and palette files.
- The same boxes in YOLO and COCO form give equal records.
- A class-folder Dataset gives records with no boxes.
- `json.dumps` accepts the summary.
- Two runs of each augmentation function give the same Dataset ID. Adding an image leaves the other output files unchanged.
- `record`, then `check`, passes for one edit, for two edits of the same image, and for an edit after a program record.
- Putting the kept original back restores the first Dataset ID.
- `check` fails after an unrecorded edit, and names what does not match. It reports unknown when there is nothing to compare with.
- A Dataset ID from a published manifest equals the ID from the same files on disk.
- Records survive a write and read unchanged, and earlier lines stay byte for byte the same.

**Already tested:** with Albumentations 2.0.8, seeds from the image path repeat exactly, and adding an image leaves the others unchanged. `ReplayCompose` output can hold NumPy arrays, which `json.dumps` rejects, so do not store it as is.

[b-data]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/docs/agents/data.md
[b-ann]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/annotations.py#L70
[b-acq]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/acquisition.py
[b-stage]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/augmentations.py#L516
[b-variant]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/src/sightkit_learn/data/augmentations.py#L560
[b-test]: https://github.com/matthewdmanning/feral-vision/blob/0788e030394285ef053a6fc64101852c24235f8d/tests/test_augmentations.py
[b-design]: ../external_refs/2026-12-12-data-versioning-augmentation-eval.md
[b-replay]: ../external_refs/2026-12-12-replay-sensitivity-results.md
[b-fix]: https://github.com/matthewdmanning/feral-vision/tree/0788e030394285ef053a6fc64101852c24235f8d/tests/fixtures
[x-pil]: https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open
