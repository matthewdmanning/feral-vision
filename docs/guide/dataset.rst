Datasets, publication, and DVC
==============================

Ownership and actual process
----------------------------

Workflow scripts acquire and transform data. DVC registers each selected,
prepared Dataset with ``dvc add`` and uploads its cached contents with
``dvc push``. A Dataset Variant is registered the same way as a raw Dataset.
There is no fixed raw/preprocessed/augmented DVC pipeline or ownership of those
entire parent directories. The old ``dvc.yaml`` and its acquisition/processing
wrappers have been removed; existing Dataset files are preserved.

The unit of registration is one Dataset root containing ``images/`` and
``annotations/``. Each root has one sibling ``<root>.dvc`` metadata file.
Select separate, non-overlapping roots for the raw Dataset and each Variant.
Their names and locations come from the producing workflow; DVC does not
require specific raw or augmented parent directories. Do not register the
repository's entire ``data/`` tree.

The intended flow is::

   acquire if absent -> raw Dataset -> register with DVC
                           |
                           +-> modify if requested and Variant absent
                                  -> Dataset Variant -> register with DVC

   selected registered Dataset -> retained payload + manifest publication
                               -> GPU staging -> training and MLflow evidence

Reuse a verified existing Dataset or Artifact. Acquisition, registration, and
publication are separate operations; an existing upstream result must not be
recreated merely to start training.

The local registration command is implemented. The cloud acquisition/publication
build still bypasses it; connecting the exact DVC version to the retained
manifest remains open work. See ``ACTION_ITEMS.md``. GPU training continues to
consume an already-published Artifact and does not run DVC.

Acquire a new data source
-------------------------

Every acquisition starts from a Hydra config under
``feral-vision/conf/acquisition/``, run by one entrypoint::

   uv run python feral-vision/scripts/acquire.py \
       --config-name acquisition/atrw_reid_train            # dry run: plan only
   uv run python feral-vision/scripts/acquire.py \
       --config-name acquisition/atrw_reid_train acquisition.dry_run=false

The config lists each source file under ``sources`` with a ``uri`` and a
pinned ``md5``, a ``converter``, the ``license`` and a ``workspace``. The
workflow, in ``sightkit_learn.data.acquisition``, is the same for every
source:

1. **Fetch.** ``gs://bucket/object`` goes through the Cloud Storage JSON API
   with ``sightkit_learn.google_cloud`` credentials (anonymous under the
   Claude Code agent proxy, Application Default Credentials elsewhere).
   ``https://`` and ``http://`` use a plain download; ``file://`` and local
   paths are copied. Every file must match its MD5 before it is used.
2. **Unpack.** Archives are detected by content: tar in any compression,
   zip, or a single-file ``.gz``. Archives are untrusted, so tar uses Python's
   ``data`` filter and zip members with absolute paths, ``..`` or links are
   rejected. Other files are kept unchanged.
3. **Convert.** The ``converter`` is a partial Hydra target called as
   ``converter(unpacked_sources, payload)``. ``class_directories`` turns an
   image source and a CSV label list into ``images/<class>/<file>`` (the
   ``ImageFolder`` layout) and copies the label source into ``annotations/``.
4. **Record.** ``<workspace>/dataset-input.json`` stores the sources, MD5s,
   license and converter counts. It is written last; the staged workspace is
   then moved into place in one step.

A workspace with ``dataset-input.json`` is complete, and a later run does
nothing. Any other existing workspace is refused. The result is the layout the
Dataset Artifact publisher and ``register.sh`` accept, so registration and
publication follow unchanged.

The ATRW tiger re-identification example (``atrw_reid_train``) shows two
archives in a public Cloud Storage bucket: the images and a separate labels
archive. Only the 1,887 listed images of 107 tigers become part of the
Dataset; 1,505 unlabelled images are left out and counted. It is a dry run by
default. Its license, CC BY-NC-SA 4.0, forbids commercial use. Train on it with
``--config-name runs/atrw_reid``; see :doc:`training`.

.. _convert-images:

Convert images for the built-in loader
--------------------------------------

The built-in loader reads JPEG, PNG, GIF, and WebP. Convert other images
before you register and publish the Dataset, because a published Artifact cannot
change. Preflight blocks every other file in ``images/``. An animated GIF passes
preflight, because only file names are read, but training stops at it.

The loader turns each image upright by its EXIF orientation, as image viewers do.
Draw boxes and masks on the upright image.

Convert HEIC images yourself, with any tool, before you add them to the Dataset.
Save them upright, and keep each file stem that an annotation file uses.

For BMP, TIFF, and AVIF images, use the command below. From the repository root,
replace both workspace names:

.. code-block:: bash

   uv run --frozen python feral-vision/scripts/convert_images.py --config-name conversion/png conversion.source=data/raw/WORKSPACE conversion.destination=data/raw/NEW_WORKSPACE

A workspace is the folder that an acquisition writes, with ``payload/`` and
``dataset-input.json``. The command writes a new workspace and leaves the source
unchanged. ``--config-name conversion/jpeg`` writes smaller files that lose some
detail.

- **Names.** Each image keeps its file stem, so it still matches its annotation
  file. The command stops when two images would get the same name. COCO JSON and
  CSV lists still hold the old file names.
- **Orientation.** Images are saved upright, as image viewers show them. Check the
  boxes and masks of the rotated images; the command logs how many there are.
- **Reduced data.** Extra pages are dropped, CMYK becomes RGB, and color above 8
  bits becomes 8-bit. JPEG also drops transparency and 16-bit gray. The command logs
  how many images changed.

The new ``dataset-input.json`` records the settings and the number of images
converted. Then register and publish the new ``payload/``.

Register one prepared Dataset
-----------------------------

Requirements:

* Git and DVC are initialized in the current repository. This checkout already
  contains ``.dvc/``. Use the locked DVC 3.67.1 with GCS support; Bash and
  ``realpath`` are required by the shell entrypoint.
* The selected directory exists inside that repository and contains
  ``images/`` and ``annotations/``. The registration script checks these
  directories and repository containment; the producer must validate actual
  data completeness, annotation format, and provenance before registration.
* A default DVC remote is configured with credentials and permission to upload.
  The project's durable remote is the dataset-only bucket's ``/dvc`` prefix.
  No bucket URI is stored as an unexpanded environment variable in tracked
  configuration. Local remote configuration stays in ``.dvc/config.local``.

Load the dataset-only bucket URI from the shared Parameter Manager settings.
Run this from the repository root to configure the remote; it does not create
a bucket or upload data:

.. code-block:: bash

   bash -euc '
   eval "$(uv run --frozen python feral-vision/scripts/resolve_project_id.py --export)"
   source feral-vision/scripts/cloud/load_training_parameters.sh
   load_training_parameters
   : "${TRAINING_DATA_BUCKET_URI:?Export the dataset-only bucket URI}"
   uv tool run --from "dvc[gs]==3.67.1" dvc remote add --local --default --force gcs "${TRAINING_DATA_BUCKET_URI%/}/dvc"
   '

Then export ``DATASET_ROOT`` as the selected prepared Dataset directory. This
command records and uploads it:

.. code-block:: bash

   bash -euc '
   : "${DATASET_ROOT:?Export the selected prepared Dataset directory}"
   uv tool run --from "dvc[gs]==3.67.1" bash feral-vision/scripts/data/register.sh "$DATASET_ROOT"
   '

``feral-vision/scripts/data/register.sh`` verifies the directory, requires a default remote,
then runs these operations for exactly that root:

.. code-block:: bash

   dvc add "$dataset_root"
   dvc push "${dataset_root}.dvc"

This last snippet describes the script internals; use the complete operator
command above. Registration does not download, preprocess, augment, synchronize
an entire plain-data tree, or publish the training manifest.
A failed upload remains a failed registration; the shell stops and reports
DVC's error. It does not automatically retry or publish a success manifest.

Outputs are the sibling ``.dvc`` metadata, a Git ignore update, local cache
entries, and uploaded DVC cache objects. No ``dvc.lock`` is created or required.
Retain the ``.dvc`` and ignore changes in Git using the normal commit/PR workflow.
The repository's ignore rules allow these files under ``data/`` while keeping
Dataset contents ignored. ``dvc push`` transfers data; it does not publish Git
metadata. See the official `add reference
<https://dvc.org/doc/command-reference/add>`_ and `push reference
<https://dvc.org/doc/command-reference/push>`_.

DVC records content identity, not how those contents were produced. Retain
source Dataset identity, operations, resolved configuration, image order, and
random seed in provenance, linked to the selected ``.dvc`` version. The custom
publisher does not yet establish this link automatically.

Inspect local state without using the Windows project virtual environment:

.. code-block:: bash

   uv tool run --from 'dvc[gs]==3.67.1' dvc status --json

``{}`` means local tracked contents match their recorded state; it does not
prove remote availability or that a Dataset has been registered at all.
A fresh checkout with no registered Dataset can also report ``{}``.

Dataset formats and producer responsibilities
---------------------------------------------

The legacy ``DatasetSource`` reader scans immediate children of ``images/`` and
``annotations/`` and matches filenames by stem. YOLO ``.txt`` rows contain class
index and normalized ``x_center y_center width height``. Masks use ``.png``,
``.jpg``, ``.jpeg``, or ``.bmp``. ``names.yaml`` is excluded from matching.
Pass ``DatasetSource(annotation_types=...)`` to load only some annotation types.
That reader has no classification JSON or COCO JSON support. Other dataset
readers are selectable through Hydra: native ``torchvision.datasets.ImageFolder``
and ``CocoDetection`` require neither custom Annotation objects nor conversion
to the legacy reader's format. Dataset publication layout and the selected
runtime reader's sample contract are separate concerns.

The implemented producers have different contracts:

* ``fetch_coco`` writes nested ``images/coco_train2017/`` and
  ``annotations/coco_train2017/instances_train2017_animals.json`` under its
  configured root. It reuses existing files and skips failed image downloads
  after logging warnings. Completion alone does not prove a complete Dataset.
* ``export_coco_train2017`` in ``feral-vision/scripts/pull_coco_train2017.py`` uses FiftyOne's
  COCO 2017 train detection zoo and the ten animal classes, with a sample limit
  of ``max_epochs * batch_size``. It writes flat ``images/`` and
  ``annotations/instances.json`` and refuses an existing export directory.
* ``preprocess`` in ``src/sightkit_learn/data/transforms.py`` transforms one image in memory; it
  is not a Dataset-producing stage. The older image-only ``run_augment_stage``
  does not preserve detection annotations and is not the registration workflow.
* ``materialize_detection_variant`` co-transforms YOLO boxes and images using
  the operations and ``seed`` of the Hydra augmentation config. Each image's
  random seed comes from ``seed`` and the image's path, so adding an image does
  not change the others. Its producer must retain the source Artifact link,
  operations, and seed as lineage.

Images and labels change only through operations in the Hydra config. Do not edit
them by hand.

COCO acquisition requires either a compatible native reader or conversion for
the legacy per-image annotation reader. Registering raw COCO with DVC is valid;
the Training Script must select a reader and transforms matching its format.

Runtime batches
---------------

Training and inference use PyTorch DataLoaders constructed by Hydra through
the shared ``data.loading.instantiate_dataloader`` function. Native fixed
tensor/label samples use PyTorch's default collation. The existing
``data.batching.collate_vision`` retains variable-size image lists and per-image
target dictionaries; ``collate_huggingface`` retains ragged processor labels.
The former ``training.batching`` import paths remain available.

For native COCO boxes and masks, select ``torchvision.datasets.CocoDetection``
inside ``torchvision.datasets.wrap_dataset_for_transforms_v2`` with
``target_keys: [boxes, labels, masks]``. Configure joint v2 transforms on the
underlying dataset and ``collate_vision`` on its DataLoader. TorchVision supplies
the typed XYXY boxes and masks; no project annotation class is required. See
the `official v2 example <https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html>`_.

Existing ``AnnotationDataset`` and ``StreamingAnnotationDataset`` remain
supported for stem-matched payloads. They yield CHW image tensors with decoded channel count/bit depth and loaded
Annotation objects; their optional ``target_transform`` can select a tensor
representation. Their optional ``transforms`` changes the image and annotations
together; ``data.transforms.AnnotationTransform`` runs a list of Albumentations transforms.
``BoxCropDataset`` yields one crop and class index per box. Pass an
``ImageReadMode`` as ``DatasetSource(mode=...)`` to read every image as gray or RGB.
To select an image size and fit for training, see :ref:`image-fit`.
These custom datasets are compatibility options, not a
required representation for training or inference.

Custom sources may yield arbitrary annotation structures from human annotation,
distillation (future), or other upstream processes. Configure the dataset and collator
to retain the structure expected by the chosen model/loss/metric. Soft teacher
distributions do not become hard labels automatically. The configured external
training criterion can receive nested targets with tensors moved to the model's
device; non-tensor metadata is retained.

Labeled inference keeps targets outside the model call and yields them beside
native predictions for accuracy scoring. See :doc:`inference` for configuration
and :doc:`training` for task-specific training batch contracts.

Cloud publication: existing implementation
------------------------------------------

``feral-vision/deploy/cloudbuild.prepare.yaml`` runs two images sharing ``/workspace``:

1. ``_ACQUISITION_IMAGE`` runs ``feral-vision/scripts/cloud/acquire_data_subset.sh`` with
   ``MAX_EPOCHS`` and ``BATCH_SIZE`` (build defaults 50 and 16). It writes
   ``payload/images/``, ``payload/annotations/instances.json``, and
   ``dataset-input.json``. Metadata contains ``dataset``, ``source``, and
   ``provenance`` with classes, sample limit, and ``random_seed: null``.
2. ``_DVC_IMAGE`` runs ``feral-vision/scripts/cloud/publish_dataset_artifact.sh`` and calls
   ``publish_dataset_artifact``. Despite the image substitution name, it runs
   no DVC commands. Its Dockerfile is now
   ``feral-vision/deploy/dataset-publisher/Dockerfile``, selected by
   ``feral-vision/deploy/cloudbuild.dvc-image.yaml``.

Required substitutions are ``_ACQUISITION_IMAGE``, ``_DVC_IMAGE``,
``_TRAINING_DATA_BUCKET_URI``, ``_DATASET_ARTIFACT_PREFIX``, and
``_GCS_URI_PREFIX``. Supply reviewed digest-pinned images, an existing
dataset-only bucket URI, a new reviewed Artifact prefix of the form
``data/<data config>/<version>``, and the URI
scheme/separator from configuration. Image pinning is an operator requirement; the YAML
does not enforce it. Verify the configured build service account before use.

The publisher needs Python, the project publication module,
``google.cloud.storage``, credentials, and object creation/retention permissions.
Its shell requires exported ``TRAINING_DATA_BUCKET_URI``,
``DATASET_ARTIFACT_PREFIX``, and ``GCS_URI_PREFIX``. Optional inputs are
``DATASET_PAYLOAD_DIR`` (default ``/workspace/payload``), ``DATASET_INPUT_PATH``
(default ``/workspace/dataset-input.json``), and ``DATASET_RETENTION_DAYS``
(default 365, at least one). Acquisition carries FiftyOne and MongoDB in its
own image; publication does not need those dependencies.

The publisher checks directories and basic metadata, not annotation semantics,
non-empty payloads, or full provenance. It uploads each file with
``if_generation_match=0`` and Unlocked retention, then writes
``dataset-artifact.json`` last. The manifest carries input metadata plus
``files[relative_path] = {sha256, generation}``. Success prints the Artifact URI::

   <TRAINING_DATA_BUCKET_URI>/<DATASET_ARTIFACT_PREFIX>/
     payload/images/...
     payload/annotations/...
     dataset-artifact.json

A failed publication can leave a partial prefix. Diagnose before retrying and
use a new reviewed prefix for a fresh publication. This custom publication still
needs integration with the exact registered DVC Dataset version.

Remaining training seam
-----------------------

``feral-vision/scripts/data/make_variant.py`` corrects a published Dataset to
fit the model of a Run Recipe. It reads every requirement from ``model.details``,
registers the new Variant with DVC, then publishes it. See
``docs/agents/data.md``, section "Correct a Dataset to fit its model".

VM staging accepts any annotation format, including class directories with
no annotation files. Preflight checks that the stored payload is exactly the
files and generations listed in the pinned manifest, and VM staging checks each
file's SHA-256. For the built-in loader, preflight also checks that every image
has the annotation type that the task needs, and that TorchVision can decode its
format. For box tasks, it reads up to 20 label files. It cannot check the annotations that
a configured ``train.dataloader`` reads.
The VM stages the published input on local SSD, and MLflow and terminal
evidence record its manifest SHA-256. See
:doc:`training` for the deployment workflow. No live cloud or GPU validation was
performed for this redesign.
