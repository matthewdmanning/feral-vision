# Data and ingestion

Use this guide when changing data ingestion, dataset layout, or dataset
publication. Data operation entrypoints live in
[`feral-vision/scripts/data/`](../../feral-vision/scripts/data/).

## Data flow

`Data Source Adapter -> request -> optional transform or format -> Dataset`

`Dataset -> modification -> Dataset Variant`

`Dataset or Dataset Variant -> Publish -> Dataset Artifact`

A Dataset Variant is a Dataset. The `dataset-artifact.json` manifest owns the
file list of a Dataset Artifact.

The existing publication workspace has `images/` and `annotations/` directories.
The selected format determines annotation packaging; COCO can use a shared
`annotations/instances.json`. The legacy `DatasetSource` reader instead matches
annotation files to image stems: masks use `.png` or `.jpg`, YOLO boxes use
`.txt`, and `names.yaml` records class indices. That reader does not
support classification JSON or raw COCO JSON and scans only immediate children
of these directories. Its limitations are not requirements on other dataset
readers: Hydra can instantiate native PyTorch/TorchVision datasets directly.
For example, `ImageFolder` reads class directories and `CocoDetection` reads
COCO JSON; neither requires project Annotation objects or a format conversion.
The COCO output from `feral-vision/scripts/fetch.py` is incompatible with the legacy reader;
select a compatible native reader when consuming that format.

## Image channels

**Requirement:** every image in a training batch has the channel count that the
model config declares in `model.details.in_channels`: 1 for gray, 3 for RGB.
One Dataset can hold gray and color files; what counts is the decoded image.

| Part | What it does |
| --- | --- |
| `conf/model/*.yaml` | Declares `details.in_channels`. Every model config must. |
| Built-in loader | Converts every image to that count. Accepts only 1 or 3. |
| Configured `train.dataloader` | Must deliver that count itself. |
| Preflight | Blocks a recipe that declares no count, or one its loader cannot read. |

`config.requirements.required_image_channels` holds the rule for the loader and
both preflight scripts. Preflight does not open image files, so it cannot check
the output of a configured `train.dataloader`.

What each reader and model family accepts, including formats, bit depth, value
range, and EXIF orientation, is in
[Image input requirements](../external_refs/image_input_requirements.md).

## Image orientation

**Requirement:** boxes and masks describe the upright image, which is the one that
image viewers and labeling tools show.

A camera can store a photo on its side, with an EXIF tag that tells how to turn
it. The built-in loader applies the tag to JPEG, PNG, and WebP images, and
`data.image_measurements` reports the upright size. `data.orientation` reads the
tag. OpenCV applies it to masks too.

- Labels drawn on the unrotated pixels of a tagged photo do not match the loaded
  image. Convert the image or correct the labels.
- The loader finds WebP by its suffix, so a WebP file named `.jpg` is not turned.
- `run_augment_stage` and the sweep preview read images without the tag, so their
  output can stay on its side. `materialize_detection_variant` applies it.

## Annotation files per image

**Requirement:** a Dataset for the built-in loader has at most one annotation
file of each type that its task uses, for each image. Files are filtered before
they are loaded, so an unused type is never opened:

| `train.task` | Files read |
| --- | --- |
| `detection` | Boxes (`.txt`) |
| `classification` with `data.fit=crop_to_box` | Boxes |
| `semantic_segmentation` | Masks (`.png`, `.jpg`, `.jpeg`, `.bmp`); also boxes with `crop_to_box` |
| Any other | All |

`config.requirements.used_annotation_types` holds this rule. Preflight reads the
file names in `dataset-artifact.json`. It blocks two files of one used type for
an image, and warns when an image has other extra files. A recipe with its own
`train.dataloader` chooses its files itself, so preflight only warns.

## Dataset, recipe, and model fit

Deployment preflight compares the Dataset, the Run Recipe, and the model before
a VM exists. The rules are in `config.requirements`, and return a `Finding` with
`PASS`, `WARN`, or `FAIL`. `FAIL` blocks the deployment.

| Check | Compares | `FAIL` | `WARN` |
| --- | --- | --- | --- |
| `model_task` | `train.task` with the task that the model's source states | They differ, or the task or source is unknown | The source states no task, or the task is `generic` |
| `model_classes` | `train.num_classes` with the model head and the length of `data.class_similarity` | They differ, or the count is below 1 | The config states no head size, the task is `generic`, or a Torch Hub count differs: TorchVision detection models count the background |
| `image_size` | `data.image_size` with the size facts in `model.details` | It breaks a rule of `check_image_size` | It only differs from `input_size`, no `input_size` is recorded, or `train.dataloader` does not use `data.image_size` |
| `image_normalization` | `model.details.image_mean` and `image_std` with `in_channels`. Only for `classification` with `data.fit=crop_to_box` and the built-in loader | One is missing, a count differs, or a standard deviation is not positive | A Hugging Face or Torch Hub model config states neither |
| `image_files` | Names of the files in `images/` with what the built-in loader reads | No image is directly in `images/`, or a file name there is not JPEG, PNG, GIF, or WebP: see [Image formats](#image-formats) | Images in subfolders, which the loader ignores, or `train.dataloader` reads the images |
| `annotation_type` | File names with the type that the task needs | An image has no annotation of that type | `train.dataloader` reads the annotations, or the task has no rule in the table above |
| `recipe_paths` | Each path under `data.root` in `train.dataloader` with the `files` list of `dataset-artifact.json` | A path is not a file or a folder of the Dataset; the message names the first and the count | None |
| `label_file_names` | The `file_name` of each image in a COCO JSON file, or the file-name column of a CSV label list, that the recipe reads, with the files in its image folder | An image is missing; the message names the first and the count. A converted image keeps its old name in these lists. Also: the file is not valid JSON, has no COCO `images` list, or a CSV has none of `file_name`, `filename`, `image`, `image_path`, `path`, or `file` | None |
| `dataset_classes` | `train.num_classes` with `annotations/names.yaml`, or the class folders that `ImageFolder` reads | They differ, or `names.yaml` does not number its classes from 0 without gaps | The Dataset does not name its classes |
| `box_files` | Up to 20 label files, when the built-in loader trains on boxes | A row is not a box, such as a polygon, a box passes the image edge, or a class ID is not below `train.num_classes` | No sampled file has a box |

The image folder of a label list is the folder that the recipe names next to it,
or `images/`. `recipe_paths` and `label_file_names` read only the paths and
names, never the images, and run only when the recipe has a `train.dataloader`.

[`check_recipe.py`](../../feral-vision/scripts/check_recipe.py) runs the first four
checks without a cloud call, while you write a recipe. `cloud_preflight.py` runs
them on a running VM. No check opens an image, and `box_files` reads only a
sample of the labels: a damaged image, or a wrong label outside the sample, still
fails during training.

## Conform data to a model

Image measurements and image fitting have one purpose: to conform data to the
requirements of a model, for training or inference. They are steps of those
workflows, not a standalone module. Do not use them to version, edit, or curate
a Dataset.

- `data.image_measurements` reads image sizes, channels, and box sizes from file
  headers and labels, to compare them with `model.details`. Sizes are those of the
  upright image: see [Image orientation](#image-orientation).
  `read_image_measurements` returns one entry per image, and
  `summarize_image_measurements` returns a JSON summary. Boxes come from
  `annotations/<image name>.txt` in YOLO format, as in the training loader, or
  from `annotations/instances.json`.
- [`data.fit`](training.md#built-in-loader) resizes, pads, or crops images while
  training loads them. It saves no images.

## Recorded changes

Images and labels change only through operations in the Hydra config, such as
`conf/augmentation/`. Do not edit them by hand. The existing tools record each
change:

- The Hydra config records the operations and the seed. MLflow stores the
  resolved config of each training run.
- DVC versions the Dataset: see
  [Dataset tracking boundary](#dataset-tracking-boundary).
- `dataset-artifact.json` lists the SHA-256 of every published file.

`run_augment_stage` and `materialize_detection_variant` seed each image from the
configured seed and the image's path. The same config and Dataset therefore give
the same images, and adding an image does not change the others.

## Runtime packaging for training and inference

Dataset readers and transforms establish the native sample contract. For COCO
boxes/masks, TorchVision's `wrap_dataset_for_transforms_v2` wraps `CocoDetection`
and supplies per-image `boxes`, `labels`, and `masks`; v2 transforms operate
jointly on the image and typed targets. This reader/wrapper path is tested
without downloading data. Retain native dataset structures whenever they fit.

Custom sources are also valid, including human annotation and distillation
(future).
Their targets can be soft distributions, masks, keypoints, embeddings, polygons,
or other structures accepted by the configured consumer. The examples above
are not an annotation whitelist. Select a Dataset/IterableDataset and collator
that retain the required structure; the loss or accuracy metric determines its
meaning. Shared loader construction and labeled inference do not infer labels,
convert teacher targets to hard classes, or require Annotation subclasses.
Device transfer preserves target dtypes. Read the
[precision guide](../guide/precision.rst) before changing image scaling,
floating precision, or annotation dtypes.

`AnnotationDataset` and `StreamingAnnotationDataset` remain optional consumers
of the existing stem-matched payload. Their default output is a CHW image tensor
plus loaded Annotation objects. TorchVision decoding preserves channel count
and supported source bit depth, including grayscale/RGBA and uint16 PNG; RGB
conversion, scaling, and normalization require the selected processor. `target_transform` selects an existing
conversion when a consumer needs tensors. Their optional joint `transforms`
receives the image and annotations together; `data.transforms.AnnotationTransform`
runs Albumentations transforms on them and keeps boxes in normalized YOLO form.
`BoxCropDataset` yields one `(crop, class_id)` per box for classification.
`DatasetSource(mode=...)` takes a TorchVision `ImageReadMode` to read every image
as gray or RGB, and `load_annotations` skips the image. The training loader uses
these to apply `data.fit`; see [Built-in loader](training.md#built-in-loader).
These are the retained project
dataset implementations; native library datasets remain selectable through Hydra.

Labeled inference uses `Predictor.predict_dataset`: it yields native
predictions alongside original targets without forwarding labels into the
model. Pair batches use indices zero and one. Other batch containers select
inputs/targets explicitly through Hydra-instantiated standard callables, such
as `operator.itemgetter` or `operator.attrgetter`. Input-only streams continue
using `predict_batches`. See [Inference](inference.md).

Published Dataset Artifacts use this layout, named after the data config. See
[Bucket layout](bucket-layout.md) for every folder in the dataset bucket:

~~~folder
data/<data config>/<version>/
├── payload/
│   ├── images/
│   └── annotations/
└── dataset-artifact.json
~~~

The dataset-only bucket is the source for Dataset Artifacts. Its Terraform root
is [`feral-vision/terraform/buckets/dataset/`](../../feral-vision/terraform/buckets/dataset/). It has
Object Versioning off, a 7-day soft-delete window, Object Retention Lock
enabled, and least-privilege access for the Cloud Build publisher and training
readers. General storage must not be a source for a Dataset Artifact.

`dataset-artifact.json` lists every payload file with its SHA-256 and Cloud
Storage generation. The publisher writes each object once with
`if_generation_match=0` and sets Unlocked object retention on it, so a published
generation cannot be replaced or deleted before its retain-until time.

GPU training does not run DVC. The training VM stages the published payload and
the exact `dataset-artifact.json` onto its local SSD and records that manifest's
SHA-256 in MLflow lineage and terminal training evidence. See the
[Dataset Artifact boundary](cloudops.md#dataset-artifact-boundary). Do not write
run evidence back over a reviewed training input in place. A missing or
malformed `dataset-artifact.json`, or a payload that differs from the files and
generations it lists, fails deployment preflight. Preflight also checks the
annotation type for the built-in loader. With `train.dataloader`, the Run Recipe
must select a reader for the format.

## Acquiring a new data source

Start every acquisition from a Hydra config in
`feral-vision/conf/acquisition/` and `feral-vision/scripts/acquire.py`; see
[its README](../../feral-vision/conf/acquisition/README.md). Sources are
`gs://`, HTTP(S), `file://` or local paths with pinned MD5s. Tar, zip and
single-file gzip archives are unpacked with containment checks. A partial
Hydra `converter` writes the canonical layout. `dry_run=true` fetches nothing;
a workspace with `dataset-input.json` is complete and a re-run is a no-op.
Add Python only for a new label format, as a new converter in
`sightkit_learn.data.acquisition`.

## Image formats

**Requirement:** `images/` in a Dataset for the built-in loader holds only JPEG,
PNG, GIF, and WebP files, the formats that TorchVision's `decode_image` documents.
Preflight blocks every other file name, such as BMP, HEIC, JPEG 2000, raw photos,
and text files. It does not open images, so it cannot find an animated GIF: the
loader stops at one with a `ValueError` that names the file.

`feral-vision/scripts/convert_images.py` converts BMP, TIFF, and AVIF to PNG or
JPEG, between acquisition and registration. It reads one workspace (`payload/` and
`dataset-input.json`) and writes a new one. Settings are in
`conf/conversion/`; see
[its README](../../feral-vision/conf/conversion/README.md) for the command.

- HEIC images are not converted. Users convert them with a tool of their choice
  before the images join the Dataset. The converter stops when it finds one.
- Images keep their folder and stem, so stem-matched annotations still fit. COCO
  JSON and CSV lists keep the old file names.
- Images become upright by their EXIF orientation. Annotations must describe the
  upright image.
- PNG keeps 16-bit gray images. The detection loader scales 8-bit and 16-bit
  images to 0 to 1, each by its own type.
- Extra pages, CMYK, color above 8 bits, and what JPEG cannot hold are reduced.
  The converter logs how many images changed.
- `image_conversion` in the new `dataset-input.json` records the settings and
  counts.

`config.requirements` lists the formats: `READABLE_IMAGE_SUFFIXES` for preflight,
and `CONVERTIBLE_IMAGE_SUFFIXES` for the converter.

TorchCodec does not replace this step: its docs list AVIF and HEIC, but not BMP
or TIFF.

## Acquisition and publication

An acquisition image is source-specific. It writes a canonical
`/workspace/payload/images/` and `/workspace/payload/annotations/` layout. The
publication image validates this shared workspace, uploads the payload and
`dataset-artifact.json` with object retention, and prints the artifact URI.

Every publication supplies immutable acquisition and DVC image digests and a
new, reviewed `DATASET_ARTIFACT_PREFIX` of the form
`data/<data config>/<version>`. The prefix is intentionally a required
build substitution: a rerun must choose a new artifact prefix rather than
overwrite a training input. New download sources implement this workspace
layout without adding their download libraries to the publication image.

Publication scripts and the publication API require `GCS_URI_PREFIX`, the
URI scheme placed before a bucket name (`gs://`), in the environment. Cloud Build supplies it through `_GCS_URI_PREFIX`. The bucket URI
remains in `TRAINING_DATA_BUCKET_URI`; no URI prefix is hard-coded.

## Dataset tracking boundary

Scripts and source adapters own acquisition, conversion, and augmentation.

Use `feral-vision/scripts/data/register.sh DATASET_ROOT` from the selected DVC repository,
with DVC available on PATH and a default remote configured. It checks repository
containment and the two Dataset directories, then runs `dvc add` and a targeted
`dvc push`. It does not validate annotations or provenance, run acquisition,
synchronize unrelated data, publish the retained manifest, or create `dvc.lock`.
The producer must validate its Dataset before registration. Select independent,
non-overlapping Dataset roots; retain the generated sibling `.dvc` metadata and
Git ignore changes in Git. Ignore rules allow these metadata files under
`data/` without including data files.

## Correct a Dataset to fit its model

Use `feral-vision/scripts/data/make_variant.py` on a CPU machine, never on a GPU
VM. It compares a published Dataset with `model.details` of a Run Recipe, and
reads no requirement from anywhere else:

| Model fact | What the images must have | Correction |
| --- | --- | --- |
| `input_size` with `fixed_input_size` | That height and width | Shrink to fit, then pad |
| `min_input_size` | At least that size | Pad |
| `size_divisor` | Sides that are a multiple of it | Pad |
| `in_channels` | That many channels, 1 or 3 | `ToGray` or `ToRGB` |

Only a recipe with its own `train.dataloader` reads image files as they are. The
built-in loader resizes every image to `data.image_size` and converts it to
`in_channels`, so for it the command changes nothing. Deployment preflight
(`dataset_fits_model_files`) blocks a Dataset whose files break a model fact when
the recipe has a `train.dataloader`. Preflight may change its output: with
`--variant-dvc-repo` and `--variant-run-id` it runs this workflow itself, names
the Variant `data/<data config>-fit/<version>`, and creates a run-settings
version called `--variant-run-id`. The saved plan then names the old Dataset, so
preflight still fails; commit the printed `.dvc` file and repeat it with
`--var run_id=<that run id>`. Without the flags, preflight only names this
command.

A fact that the model config leaves unset is not corrected. `--kinds` selects
`size`, `channels`, or both. A fitting Dataset changes nothing. Otherwise:

1. The command derives an augmentation (name, `--seed`, Albumentations operations)
   and applies it with `materialize_detection_variant`. Boxes stay valid.
2. It checks that the Variant now fits. If not, nothing is registered.
3. `scripts/data/register.sh` registers the Variant with DVC.
4. It publishes a new Artifact. `dataset-artifact.json` holds the DVC `md5`, the
   source Artifact URI, the operations, the seed, and the model.
5. It logs the same record to MLflow.
6. You commit the printed `.dvc` file. With `--run-parameter`, `--project`,
   `--from-run-id` and `--new-run-id`, the command also creates a Parameter
   Manager version that copies the old run settings and names the new Artifact
   and its manifest generation. Plan with the new `run_id`.

GPU training reads only the published manifest.

## Remaining publication gaps

- `feral-vision/deploy/cloudbuild.prepare.yaml` still calls the retained payload/manifest
  publisher without DVC registration. Connect its exact Dataset to a durably
  preserved `.dvc` record and source/operation provenance. This is upstream work;
  GPU training must continue consuming the published manifest without DVC.
- `publish_dataset_artifact` checks directories and basic metadata, not
  annotation semantics, non-empty payloads, or full provenance.
- The Variant workflow runs by hand. Preflight detects a mismatch but does not
  start it: see
  [Correct a Dataset to fit its model](#correct-a-dataset-to-fit-its-model).

The publication Dockerfile is
[`feral-vision/deploy/dataset-publisher/Dockerfile`](../../feral-vision/deploy/dataset-publisher/Dockerfile).
It has no `.dvc` suffix, so DVC does not mistake it for tracking metadata.
