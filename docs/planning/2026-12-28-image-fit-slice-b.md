# Image fit, slice B: Dataset image facts

Read the [overview, rules, and contracts](2026-12-28-image-fit-contracts.md) first.

## Context

Nothing reports image sizes, channels, or box sizes for a Dataset. The agent needs them to choose between resize and crop. This slice only reads files and returns facts.

## References

- Layouts: [Data and ingestion][b-data] (YOLO `.txt`, COCO JSON, class folders)
- Code: [`BBoxAnnotation`][b-ann] reads YOLO labels; [`IMAGE_SUFFIXES`][b-acq] lists image types
- Sample data: [`tests/fixtures/`][b-fix]
- External: [Pillow `Image.open`][x-pil] reads the header without decoding pixels

## Work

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

## Verification

- Mixed sizes, plus gray, RGB, RGBA, and palette files.
- The same boxes in YOLO and COCO form give equal records.
- A class-folder Dataset gives records with no boxes.
- `json.dumps` accepts the summary.

[b-data]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/docs/agents/data.md
[b-ann]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/annotations.py#L70
[b-acq]: https://github.com/matthewdmanning/feral-vision/blob/041f61d367cb5145c83f823394612e461fcf3cd7/src/sightkit_learn/data/acquisition.py
[b-fix]: https://github.com/matthewdmanning/feral-vision/tree/041f61d367cb5145c83f823394612e461fcf3cd7/tests/fixtures
[x-pil]: https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open
