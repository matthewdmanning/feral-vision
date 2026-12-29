# Image conversion configuration

## Purpose

The built-in loader reads JPEG, PNG, GIF, and WebP. This Data-workflow step
converts BMP, TIFF, AVIF, and HEIC images to PNG or JPEG. Run it after
acquisition and before DVC registration and publication, because a published
Dataset Artifact cannot change.

## Selection

| Config | Output |
| --- | --- |
| `conversion/png` | PNG. Keeps every 8-bit pixel value. Use it unless storage is a problem. |
| `conversion/jpeg` | JPEG at `quality` 95. Smaller files that lose some detail. |

From the repository root, replace both workspace names and run:

```bash
uv run --frozen python feral-vision/scripts/convert_images.py --config-name conversion/png conversion.source=data/raw/WORKSPACE conversion.destination=data/raw/NEW_WORKSPACE
```

A workspace is the folder that an acquisition writes: `payload/` and
`dataset-input.json`. The source does not change. An existing destination is
refused.

## Settings

| Setting | Meaning |
| --- | --- |
| `source`, `destination` | Workspace to read, and workspace to create. |
| `format` | `png` or `jpeg`. |
| `quality` | JPEG quality, from 0 to 95. PNG ignores it. |
| `accept_loss` | Data that images may lose. Empty by default. |

The step stops before it writes anything when an image would lose data. The
message names the images and the loss. To accept it, list its name, for example
`'conversion.accept_loss=[pages,bit_depth]'`:

| Loss | What happens when you accept it |
| --- | --- |
| `pages` | Only the main page is kept: the first in TIFF, the primary image in HEIC. |
| `transparency` | JPEG drops the alpha channel. PNG keeps it, so PNG never stops for it. |
| `cmyk` | Colors become RGB without the image's color profile, so they are approximate. |
| `bit_depth` | Each channel keeps its top 8 bits. A 12-bit image stored in 16 bits becomes dark. |

Images in 32-bit, floating-point, or Lab color are not supported and stop the step.

## Orientation

An EXIF orientation is applied to the pixels, and the tag is removed. The result
is the upright image that image viewers show, so boxes and masks must describe
that image. The step logs how many images it rotated: check their annotations.
For all other images, the pixel size stays the same.

## Annotations

Each image keeps its folder and file stem, which is how the built-in loader
finds its annotation file. Annotation files are copied unchanged. A list that
names images with their suffix, such as COCO JSON or a CSV label list, still
holds the old names.

## Record

The new `dataset-input.json` holds the source record and `image_conversion`: the
settings, and how many images were converted, rotated, or lost data. The
publisher copies it into `dataset-artifact.json`.
