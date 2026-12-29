Training
========

Select a Hydra configuration that follows the library contracts in
``src/sightkit_learn/config/``. The files in ``feral-vision/conf/`` are a
collection of configurations previously tried; no single recipe is required
by the generic training runner.

Run in a temporary VM
---------------------

For the Terraform GPU training deployment, preflight reads the dataset bucket from
``TRAINING_DATA_BUCKET_URI`` in the repository-root ``.env.local``. Use a
``gs://`` bucket URI without an object path. Preflight removes the URI scheme
and passes the bucket name to Terraform. State is a local ``terraform.tfstate``
file in ``feral-vision/terraform/runs/training_vm/``. Keep state and saved plans
private. The bucket value is redacted in checkpoints.
Set ``TRAINING_OUTPUT_BUCKET_URI`` in the same file to the separate output
bucket URI. Preflight places training outputs under its ``runs/<recipe>``
prefix and redacts both bucket values in reports and checkpoint output.

Start inside a prepared Compute Engine container with ``sightkit_learn`` and
the runner files installed. Assume the selected data, model, DVC files and
configs already exist in Cloud Storage. Download them with the Google Python
clients (``sightkit_learn.google_cloud``) before invoking the runner. DVC files remain unchanged inputs; the
runner does not perform DVC operations or download inputs itself.

Export these environment variables:

.. list-table:: Runner inputs
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Value
   * - ``CONFIG_DIR``
     - Absolute local directory containing the selected Hydra configs.
   * - ``CONFIG_NAME``
     - Selected config name, without ``.yaml``.
   * - ``RUN_OUTPUT_DIR``
     - Local output workspace for this attempt; keep inputs separate.
   * - ``TRAINING_DATA_BUCKET_URI``
     - Existing bucket or bucket prefix that will receive run outputs.

From the repository root, run:

.. code-block:: bash

   bash feral-vision/scripts/runs/cloud_train.sh

The runner uses the selected Hydra configuration; script arguments are
forwarded as Hydra overrides.
Relative paths resolve from ``RUN_OUTPUT_DIR``. Configured absolute checkpoint
and local tracking paths are also collected, under
``external/<absolute-path-without-leading-slash>/``. Their original locations
are recorded in ``output-sources.json``.

Find your outputs
~~~~~~~~~~~~~~~~~

The runner prints the destination and saves it in ``console.log``:

``<TRAINING_DATA_BUCKET_URI>/instances/<numeric-instance-id>/<attempt-id>/``

For a manual run, set ``TRAINING_DATA_BUCKET_URI`` to
``gs://<output bucket>/runs/<runs config>/data/<data config>/<version>/<run id>``
so outputs follow the bucket layout in ``docs/agents/bucket-layout.md``.

Each attempt has a new folder. It contains:

* ``console.log``: combined stdout/stderr, including library logs and tracebacks.
* ``resolved-config.yaml`` and, after successful training, ``history.json``.
* The checkpoint at its configured relative path, or under ``external/``.
* Local MLflow files, with SQLite databases exported through consistent backups.
* ``mlflow-export/``: run metadata, metric histories, run artifacts, native model
  packages and registered model version metadata when available.
* Other regular files created in the output workspace.
* ``output-status.json``: the terminal training status, published after the
  other final uploads verify.

The VM identity needs permission to write outputs and read object metadata for
verification. Checkpoint files are replaced atomically: a failed save preserves
the previous best weights. These checkpoints do not contain full
optimizer/scheduler state for resuming training.

Handle completion and failure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The runner pauses 30 seconds between periodic exports and makes a final export
when training ends. It drains the captured logs, verifies cloud sizes and
checksums, then publishes terminal status. Local originals are retained.

A zero runner exit code and ``training_exit_code: 0`` in the terminal record
mean training and export succeeded. A failed training run still exports its
available outputs and logs and retains a nonzero status. Inspect those archived
diagnostics before cleanup or another attempt.

If export fails, keep the VM and local files. Inspect ``console.log`` and local
``export-errors.log`` and recover the export before cleanup. Starting the runner
again starts another training attempt; it is not an export-only retry.

SIGTERM and SIGINT stop the training process group before final export. Allow
enough shutdown grace for that export. Forced VM destruction is an accepted
data-loss case: only completed cloud uploads are assumed to survive.

The runner never deletes the VM. Its caller owns cleanup and must wait for
verified output preservation, including for a failed training run.

Availability
~~~~~~~~~~~~

The scripts are mirrored in ``src/templates/scripts/runs/`` and included by
the training Dockerfile when an image is built. The training VM deployment
runs the runner through the image entrypoint, ``container_train.sh``.

Training and tracking errors
----------------------------

The trainer no longer suppresses errors in configuration resolution, Dataset
lineage verification, MLflow setup/logging, or best-model publication. A
configured training run can therefore fail at these operations rather than
finish without recording the failure. No tracking configuration still means
the trainer runs without opening an MLflow run.

Best-model publication restores the current model weights and every submodule's
training mode, including frozen evaluation layers, even if publication fails. Model-source discovery reports an adapter import
or construction failure directly rather than hiding it as a missing adapter.

Training execution
------------------

The training loop accepts ``compute_loss(model, batch)``, returning a
scalar differentiable total and a dictionary of named scalar loss tensors.
The loop handles backward and optimizer updates once for both ordinary and
model-specific losses. ``training.execution.prediction_loss`` supports an
external criterion; ``model_loss`` supports TorchVision detectors returning
native loss dictionaries. Detection collation and the existing native-assigned
classification/GIoU loss live independently in ``training.detection``.

Existing ``loss_fn`` and ``task_adapter`` callers remain supported. The latter
is a compatibility facade, not a second optimizer path. Model publication
inputs can be supplied through ``input_example`` or ``input_example_fn``.

Epoch total/component losses and validation metrics are submitted together
using MLflow's native asynchronous logging. Training waits for submitted
operations before publishing the selected model and ending its owned run.
Metadata and model/artifact publication keep their existing MLflow operations.

An active caller-owned MLflow run keeps its tracking store and experiment.
Recipe tracking settings apply when training opens its own run. The trainer
does not close a caller-owned run.

``build_trainer`` places the model on ``train.device`` before constructing its
optimizer and scheduler. Module criteria move to that device too, including
buffers such as class weights. Direct ``Trainer`` callers should place the
model before binding its optimizer and supply a device-compatible criterion.

``monitor`` explicitly selects a checkpoint metric; ``mode`` is ``min`` or
``max``. ``scheduler_monitor`` independently selects the measurement supplied
to ``ReduceLROnPlateau`` after validation. Other existing epoch schedulers use
ordinary ``step()``. For compatibility, callers omitting ``monitor`` retain
selection by the first validation metric, or training loss when there are no
validation measurements.

Hydra task and provider selection
---------------------------------

Select ``train.task`` from ``classification``, ``detection``,
``semantic_segmentation``, ``instance_segmentation``, ``panoptic_segmentation``,
or ``pose``. The selected model must implement the chosen task. With
``train.loss_mode=auto``, the library selects tensor/semantic-logit criteria,
TorchVision native losses, Hugging Face task-head native losses, or Ultralytics
native losses. Ultralytics detection retains the existing classification/GIoU
objective; choose ``train.loss_mode=ultralytics`` for its full native objective.
Mask and keypoint tasks execute their native supervised losses.

No user-authored loss callback is required for these paths. Hugging Face uses
task-head ``AutoModelFor...`` classes. ``model.architecture.kwargs`` supplies
native loading/constructor options; class-count changes preserve Ultralytics'
model task through its own task map/head-adjustment functions.

``train.dataloader`` is a Hydra specification for the already-prepared dataset
and loader. It can instantiate existing library datasets and transforms. Its
explicit collator takes precedence, followed by ``train.collate_fn`` and the
built-in provider/task collator. Use ``_convert_: all`` for constructors needing
ordinary Python lists or dictionaries. Variable instance labels, masks, and
keypoints retain their native structures. Data processing/padding remains
upstream; the legacy DatasetSource annotation reader is not reinterpreted when
a different task is selected.

Hydra loader construction is shared with inference in
``data.loading.instantiate_dataloader``. The native-vision and Hugging Face
collators live in ``data.batching``; their old ``training.batching`` imports
continue to work. Standard datasets can be used directly; custom Dataset or
Annotation objects are optional. For COCO boxes/masks, TorchVision's
``CocoDetection`` plus ``wrap_dataset_for_transforms_v2`` produces native target
dictionaries and jointly transformed images. See :doc:`dataset`.

Custom data sources can supply distillation distributions (future) or structured human
annotations as targets. The external-criterion path moves nested target tensors
to the model device and preserves their structure and non-tensor metadata for
the configured loss. The loss determines their interpretation; it must accept
the selected target contract. Soft-target distillation (future) can use native PyTorch
criteria such as ``KLDivLoss`` with student log-probabilities and teacher
probabilities.
See :doc:`precision` for FP16/BF16 training practices, hardware choices, and
the current absence of shared AMP configuration.

For example, a component configuration for a prepared tensor classifier can
select existing PyTorch assets entirely through Hydra::

   train:
     task: classification
     loss_mode: auto
     loss_fn:
       _target_: torch.nn.CrossEntropyLoss
     dataloader:
       _target_: torch.utils.data.DataLoader
       _convert_: all
       dataset:
         _target_: torchvision.datasets.ImageFolder
         root: ${data.root}/images
         transform:
           _target_: torchvision.transforms.Compose
           transforms:
             - _target_: torchvision.transforms.Resize
               size: [256, 256]
             - _target_: torchvision.transforms.ToTensor
       batch_size: ${train.batch_size}

Choose a prepared dataset implementing the selected task's native targets.
The example's class-directory ImageFolder layout is a selectable library input,
not a change to the existing production Dataset layout or Run Recipe.

``runs/atrw_reid`` is a complete recipe built this way: ``train/atrw_reid``
reads the class directories that ``acquisition/atrw_reid_train`` writes and
trains ``yolo11n-cls`` to classify 107 tigers. Ultralytics' native
classification loss scales the ``uint8`` images itself, so the transform only
converts and resizes. Run it locally with::

   uv run python -m sightkit_learn.training.trainer \
       --config-dir feral-vision/conf --config-name runs/atrw_reid

It has no validation split or re-identification metrics yet. The GPU deployment
trains the recipe that preflight's ``--config-name`` selects, but this recipe has not run
there yet.

.. _image-fit:

Image size and fit
------------------

A batch needs images of one size. When a recipe does not set
``train.dataloader``, the built-in loader makes every image
``data.image_size`` pixels square. Select how with ``data.fit``:

.. list-table:: Image fits
   :header-rows: 1
   :widths: 20 45 35

   * - ``data.fit``
     - Result
     - Use it when
   * - ``resize`` (default)
     - Stretches the whole image to the square.
     - Images are close to square.
   * - ``pad``
     - Scales the whole image to fit, then centers it on a gray square.
     - Shapes must stay true. ``runs/detection`` uses it.
   * - ``crop_to_box``
     - Cuts out the boxes, then resizes the cut to the square.
     - Animals are small in the image.

Boxes and masks move with the image, through Albumentations. A box without
a size or past the image edge raises an error that names its label file. With ``pad``, border pixels of a
mask are 255. Make the loss ignore them, for example with
``train.loss_fn.ignore_index=255`` for cross-entropy.

``crop_to_box`` adds a border of ``data.crop_margin`` times the box size on each
side (0.1 by default) and grows the window to a square inside the image. If the
boxes are wider than the image is tall, the window cannot be square and the cut
is stretched. For ``classification``, each box becomes one sample with its own
class, with pixel values scaled to 0 to 1. They are then normalized with
``image_mean`` and ``image_std`` in ``model.details``, when the model config sets
them. Pretrained TorchVision and Hugging Face classifiers need both; the model
inspector finds them. Other tasks get one window around all
boxes. An image without boxes is
resized whole, and gives no classification sample.

For example, train ``runs/detection`` on box crops::

   uv run python -m sightkit_learn.training.trainer \
       --config-dir feral-vision/conf --config-name runs/detection \
       data.fit=crop_to_box data.crop_margin=0.2

Every model config must set ``model.details.in_channels``, the channel count of
its training images. The loader converts images to gray when it is 1, and to RGB
when it is 3, so a Dataset can mix gray and color files. Training and preflight
stop when the value is missing, or when the loader cannot read it. A configured
``train.dataloader`` must deliver that channel count itself.

The loader opens only the annotation files that the task uses. For example,
``detection`` reads the ``.txt`` boxes of an image and ignores a mask with the same
name. Preflight blocks an image that has two files of the type in use, or none.

Preflight also blocks a recipe that does not fit its model or Dataset:

- ``train.task`` differs from the task of the model.
- ``train.num_classes`` differs from the model head, ``data.class_similarity``, or
  the Dataset's ``annotations/names.yaml``.
- ``annotations/names.yaml`` does not number its classes from 0 without gaps.
- ``data.image_size`` breaks a size rule in ``model.details``.
- A file in ``images/`` is not JPEG, PNG, GIF, or WebP, and the built-in loader
  reads it. Convert images first; see :ref:`convert-images`.
- ``image_mean`` or ``image_std`` in ``model.details`` is missing its partner, or
  does not have one value for each channel. Checked for classification crops.
- One of up to 20 sampled label files has a polygon, an invalid box, or a class ID
  that is not below ``train.num_classes``.

It warns when nothing states the fact to compare. Read each warning before you
launch.

Use the same fit and normalization for inference as for training. A model trained on padded or
cropped images gives worse predictions on images prepared another way. Inference
does not read ``data.fit``: configure the matching transform in
``inference.dataloader``. ``sightkit_learn.data.transforms.FitImage`` is the
transform that training uses; pass it ``normalization`` as
``[image_mean, image_std]`` for a classifier that was trained with them.

.. _training-seed:

Random seed
-----------

``train.seed`` is the only seed of a training run. It is an integer from 0 to
2\ :sup:`32` - 1, and 0 by default. It sets the weights of new model layers, the
order of the training images, and the random numbers that loader workers draw.
To see how much a result depends on chance, train again with another seed::

   uv run python -m sightkit_learn.training.trainer \
       --config-dir feral-vision/conf --config-name runs/detection train.seed=1

MLflow stores the seed with the rest of the resolved configuration, in
``run_config/resolved_config.json``. Offline augmentation has its own
``augmentation.seed``.

A configured ``train.dataloader`` also uses ``train.seed``, unless it sets its own
``generator``. A custom ``sampler`` needs its own ``generator``.

Equal seeds do not promise equal results on another GPU or PyTorch version. Some
GPU operations can also differ between two runs on the same machine. See PyTorch's
`reproducibility notes <https://docs.pytorch.org/docs/stable/notes/randomness.html>`__.

MLflow publication
------------------

``tracking.serialization_format=pickle`` uses MLflow's native PyTorch model
serialization without a project inference pass or a required example/output
conversion. Dictionaries, lists, tuples, and provider output objects remain
part of the native model's behavior. Publication records the selected weights
and restores the caller's current weights and mode afterward.

``tracking.model_name`` selects the logged model name. Optional
``tracking.input_example`` and ``tracking.signature`` are Hydra-instantiated
MLflow arguments. ``tracking.serialization_format=pt2`` is available when the
selected model and explicit example/signature satisfy MLflow's tracing rules.
Native reloading uses ``mlflow.pytorch.load_model``; MLflow's PyTorch pyfunc
serving wrapper separately supports a tensor interface. Supplying an example
can cause MLflow to execute its own signature inference or serving validation.
Examples and signatures must match that native MLflow contract; they do not
impose tensor-only outputs on native model publication.

By default, MLflow loads the model in a subprocess to infer its Python
requirements. To skip that step, set ``tracking.pip_requirements`` to the
complete list, for example ``'tracking.pip_requirements=[torch==2.12.1]'``.

Dataset boundary in the training VM deployment
----------------------------------------------

Dataset versioning and publication happen upstream of GPU training. The
published Dataset Artifact is the handoff boundary. Training requires its
``payload/images/`` and ``dataset-artifact.json``. Every file under ``payload/``
is staged, so annotations may use any format the Run Recipe can read.

``dataset-artifact.json`` is the provenance record consumed by training. The
GPU workflow does not initialize DVC, generate a new ``dvc.lock``, or reproduce
the dataset. Deployment preflight parses the published manifest and records its
SHA-256; VM startup stages and re-hashes the exact manifest before training.
The container verifies the same SHA-256 again before starting the trainer.

Training image
--------------

The only supported GPU training image is ``feral-vision/deploy/Dockerfile.gcp``. Build it
through ``feral-vision/scripts/cloud/build_training_image.sh``, which uses
``feral-vision/deploy/cloudbuild.training-image.yaml`` and returns a digest-pinned Artifact
Registry reference for Terraform.

The image build composes ``runs/detection`` and imports the core runtime before
it can be pushed. GPU availability is verified later on the actual training VM.
Check Artifact Registry for an existing image before requesting a build.
Verify the selected digest against the run requirements; image age and commit
timestamps do not determine whether a build is needed.

Training VM deployment
----------------------

Preflight needs no local Docker. It confirms the deployment image digest
exists in Artifact Registry. It also parses the rendered startup script and
checks SSD path containment and container mappings. It never downloads images
or weights.

Use Terraform 1.16 or later within 1.x and the locked Google provider 8.x.
The validated toolchain is Terraform 1.16.6 with Google provider 8.7.0.

Run ``feral-vision/terraform/preflight/preflight.py`` with the exact intended Terraform
inputs before every apply. A passing preflight produces a saved Terraform plan
and ``deployment-manifest.json`` containing the plan SHA-256, digest-pinned
training image, Dataset Artifact URI, and Dataset Artifact manifest SHA-256.

Apply only through::

   feral-vision/scripts/runs/deploy_training_vm.sh --manifest feral-vision/terraform/preflight/reports/<timestamp>/deployment-manifest.json

The launcher rejects a changed plan, collects startup logs, waits for terminal
``training-evidence.json``, and verifies that the Dataset Artifact manifest hash
observed by the VM matches the hash approved during preflight.

A VM reaching ``RUNNING`` is not training success. Terminal training evidence
is the authoritative run result.

Run metadata
------------

MLflow records the resolved training configuration and the exact
``dataset-artifact.json`` used by the run, including its SHA-256. The startup
workflow also preserves that manifest beside terminal run evidence in the
operational artifact prefix.
