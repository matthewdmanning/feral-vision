Quickstart
==========

Install (development)
----------------------

This project is not published as a package. Install for local development with
``uv``:

.. code-block:: bash

   uv sync

Prepare data
------------

Workflow scripts acquire and transform data. Register one prepared Dataset with
``feral-vision/scripts/data/register.sh``; it runs ``dvc add`` and a targeted ``dvc push``.
There is no fixed DVC preparation pipeline. See :doc:`dataset` for the required
layout, default remote configuration, complete registration command, and the
remaining cloud publication integration.

Inspect local tracking without using a platform-specific project environment:

.. code-block:: bash

   uv tool run --from 'dvc[gs]==3.67.1' dvc status --json

This does not prepare data or verify the cloud remote. A result of ``{}`` can
also mean no Dataset is registered yet. Training requires a prepared Dataset
with compatible annotations; a configured default path alone does not provide one.

Train
-----

The canonical training entrypoint is ``sightkit_learn.training.trainer``:

.. code-block:: bash

   cd feral-vision
   uv run python -m sightkit_learn.training.trainer --config-dir conf --config-name runs/detection

See :doc:`training` for GCP training and further detail.

Model inspector
---------------

Run the following command from the repository root (return there after local
training). The model inspector uses the MCP 2 Python SDK and serves its tools over stdio.
The repository connector configuration and desktop bundle use the locked
environment. An MCP client launches the server with:

.. code-block:: bash

   uv run --frozen python mcp/server/main.py

Set ``PROJECT_ROOT`` when the client operates on another checkout. MCP exposes
five prep tools: ``list_adapters``, ``list_models``, ``inspect_model``,
``save_model`` and ``get_model``. There are no source-code editing tools.

``list_adapters`` reports each provider, its accepted filters and, under
``filter_values``, the valid values of filters with a fixed set. Use
``list_models(source=..., query=..., filters=...)`` for both discovery and
search. ``query`` searches model names; ``filters`` matches returned fields
exactly, before pagination. All providers accept ``model_id``,
``architecture_location`` and ``cv_task`` filters. ``cv_task`` takes a project
task (``classification``, ``detection``, ``seg_instance``, ``seg_semantic`` or
``pose``) and matches each candidate's ``cv_task`` list, which is empty when the
task is unknown:

* Hugging Face searches the Hub tag for that task (``keypoint-detection`` for
  pose). Both segmentation tasks share ``image-segmentation``, so a Hub
  candidate reports both.
* Ultralytics reads the task from the same architecture YAML that
  ``inspect_model`` uses, without network access.
* Torch Hub knows tasks only for ``pytorch/vision``, from the installed
  TorchVision's model groups; detection models whose weights name keypoints
  (Keypoint R-CNN) are ``pose``. Other repositories report none.

Ultralytics also accepts ``kind`` (``architecture`` or ``checkpoint``).
Unsupported filter fields and values are errors that list the valid ones. Follow ``next_offset``
using ``offset`` to retrieve more results; ``limit`` defaults to 100 and
accepts 1–1000.

Each tool argument carries its description, and fixed choices (``source``,
``limit``, ``offset`` and ``save_model``'s ``cv_task``) are part of the
tool schema, so invalid values are rejected before the tool runs.

Examples of MCP arguments:

* Ultralytics: ``source="ultralytics"``, ``query="yolo11"``,
  ``filters={"kind": "checkpoint"}``.
* Hugging Face: ``source="hf_hub"``, ``query="detr"``,
  ``filters={"cv_task": "detection"}``.
  ``repository`` optionally filters the author.
* Torch Hub: ``source="torch_hub"``,
  ``repository="pytorch/vision:v0.20.1"``, ``query="resnet"``.
  Hub requires a repository; there is no global repository catalogue.

Pass a candidate's ``model_id`` and ``architecture_location`` to
``inspect_model``. When ``architecture_location`` is omitted, Hugging Face
uses the model's Hub page and Ultralytics picks the constructor the filename
names (for example ``ultralytics.RTDETR`` for ``rtdetr-l.pt``); Torch Hub
requires it. The config also gets ``location_type`` (``url`` for Hugging Face,
``hub_entrypoint`` for Torch Hub, ``import_path`` otherwise).

Prep never loads weights, downloads repository archives or runs downloaded
code. It does not build a provider's model either: architecture facts come only from
what the provider documents, in its docs, config files and weight metadata. A class
in this repository has no such docs, so prep builds it on PyTorch's meta device, with
every layer but no weight data, and passes no image through it. The facts go in ``config.details``
(``in_channels``; ``output_size``, a map such as ``classes`` and
``keypoints``, or ``out_features`` when no known head matched; ``input_size``,
``min_input_size``, ``size_divisor``, ``fixed_input_size``, ``image_mean``,
``image_std`` and ``num_params``), with ``read_from`` naming their sources. A fact
that no source states is left out. ``output_size`` uses the same names as the training head size
in ``model.architecture.output_size``.

``fixed_input_size`` tells whether the model accepts only ``input_size``. It is
``false`` for TorchVision detection models, which are documented to take any size.
It is ``true`` for the vision transformers whose docs say that another size needs
new position embeddings: TorchVision's ViT, and ViT, DeiT, Hiera and I-JEPA in
Transformers. timm states it too. For other models, set it only when the model's
docs state it. Preflight cannot catch a wrong size for a model without that fact,
such as CLIP, SigLIP, LeViT, PVT or MaxViT, so read its docs. Without selected weights, a TorchVision ViT has the size that its
constructor sets.
Each side of an image must be a multiple of ``size_divisor``.

Inspection reports only what a source states. ``missing`` names an input
requirement only when the provider documents it and inspection did not find it,
such as the size multiple of a YOLO model. Read the docs that it names, and add
their link to ``read_from``. Never find a value by trying: a model can accept a
wrong size without an error.

PyTorch has no method that reports the input size of a model. Each provider states
it in its own way, so find the provider first. Verify every new model config
against this source, even when ``missing`` is empty:

.. list-table::
   :header-rows: 1

   * - Provider
     - Where it states the input requirements
   * - TorchVision classification and segmentation
     - The weights: ``transforms()`` and ``meta["min_size"]``
   * - TorchVision detection
     - The docs of the model class: ``min_size``, or the size in the name of an SSD
       model
   * - `timm <https://huggingface.co/docs/timm/reference/models>`__
     - ``pretrained_cfg``: ``input_size`` (channels, height, width) and
       ``fixed_input_size``
   * - `Transformers <https://huggingface.co/docs/transformers/model_doc/vit>`__
     - The model config's ``image_size``, and the image processor's ``crop_size``
       or ``size``. Some models take other sizes with ``interpolate_pos_encoding``,
       which this project does not pass
   * - `Ultralytics <https://docs.ultralytics.com/usage/cfg/>`__
     - The ``imgsz`` setting, which must be a multiple of the largest stride. The
       header of the architecture YAML states the strides
   * - A class in ``src/``
     - Its comments, its input layer, and any later layer that fixes the size,
       such as a ``Linear`` layer after a flatten

For a provider that is not in this table, read its docs for a tool that states the
requirements, then search the web for how to find its accepted input size.

The type of model decides which method gives its facts:

* Hugging Face reads Hub metadata and the small ``config.json`` (channels,
  label count, image size). The installed Transformers config class fills in the
  documented defaults that the file leaves out, and the Hub's safetensors metadata
  gives the parameter count. When ``config.json`` has no
  image size, the size comes from ``preprocessor_config.json``: ``crop_size``,
  then ``size``. It stays unknown when that file only limits the longest edge. A
  timm model gives its size in ``pretrained_cfg``. ``image_mean`` and ``image_std``
  come from the same files, unless the preprocessor does not normalize pixels from
  0 to 1.
* Ultralytics lists installed architecture YAMLs and known checkpoint names.
  Inspection reads architecture YAML and constructor documentation; details
  (channels) come from that YAML. The YAML's ``nc`` and ``kpt_shape`` are placeholders that Ultralytics
  replaces with the dataset's counts, so inspection records no output size;
  class names remain unknown when no published vocabulary is available.
  ``input_size`` is the size that Ultralytics trains at
  by default: 224 for classification, and 640 for detection, segmentation and
  pose. For OBB it is 1024, the size that the docs list for the published weights.
  ``size_divisor`` is the largest output stride that the YAML's header comment
  states, such as 32 in ``P3/8 - P5/32 outputs``. It is 1 for classifiers, and it is
  left out when the header states no strides. Inspection builds no model.
  ``read_from`` also gets the model and task docs pages that the YAML's
  ``Model docs`` and ``Task docs`` header comments name, and, with a
  ``size_divisor``, the ``check_imgsz`` reference that states the stride rule.
  Other tasks, such as depth, get no size facts, and a checkpoint with no matching
  YAML, such as ``yolov8n-oiv7.pt``, gets no details. A P6 model, whose
  ``size_divisor`` is 64, gets no ``input_size``: the default is for P3-P5
  models, and the docs list P6 models at other sizes, such as 1280 for
  ``yolov8x-pose-p6.pt``.
* Torch Hub reads the published ``hubconf.py`` as text and parses declarations
  without importing or executing it. For ``pytorch/vision``, inspection also
  reads the installed TorchVision's builder documentation and weight enums. Weight
  metadata gives categories, keypoint names, channels, input sizes, normalization
  and the parameter count. The docs of the detection classes give their channels and
  ``min_size``. Keypoint R-CNN and ``fasterrcnn_mobilenet_v3_large_320_fpn`` get no
  ``input_size``, because their docs state no single one. Generic Hub entrypoints get
  no details.

``inspect_model`` returns ``config``, ``cv_task``, ``metadata`` and
``missing``. Unknown or unmapped tasks retain an empty ``cv_task`` list.
Available pretrained weights are provider facts; choosing starting weights is
a separate setup choice. Constructor options supplied to inspection are saved
as configuration, not executed.

``save_model`` takes a local ``name`` plus ``config``, ``cv_task`` and
``metadata``. It saves them in ``models/registry/model_registry.json`` and
writes the config, with its ``details``, as the Hydra model config
``feral-vision/conf/model/<name>.yaml``, selected with ``model=<name>``.
Replacing an entry requires ``overwrite=True``. Configuration must satisfy
``ModelConfig``; unresolved ``???`` values currently fail save validation.

``get_model`` retrieves the saved information and Hydra YAML without contacting
a provider or MLflow. When no saved entry has the name, it looks for an
``nn.Module`` model defined in the repository's ``src`` code and marked with
``@register("name", task=...)`` (from ``sightkit_learn.models.register_model``),
as ``Net`` is with ``@register("net", task="classification")``. It reads the code without importing it and returns a ``local``
configuration whose ``location`` is the class's dotted path, with ``details``
from a meta-device build of the class (which runs its constructor). The class does
not state its image size, so ``missing`` names it. The answer also has the class
file, docstring, constructor arguments and any ``feral-vision/conf/model``
config that already points at it. ``origin`` says which branch answered. Its
``cv_task`` comes from the decorator's ``task``: one value or a list from the
same ``CVTask`` set every source uses (``sightkit_learn.tasks.CVTask``), written
as literal strings or ``CVTask`` members so it can be read without importing.
Invalid values fail when the module is imported, and the error lists the valid
ones. Without ``task``, ``cv_task`` is empty
and ``missing`` says to add it. An unregistered ``nn.Module`` (a layer or
helper) is not listed.

``cv_task`` is the one task field everywhere: ``list_models`` candidates,
``inspect_model``, ``save_model``, ``get_model``, saved registry entries and
``ModelProperties``. Entries and MLflow tags saved under the earlier name
``model_outputs`` are still read.

``get_model`` returns data only for an exact name. A near miss (other case,
part of a name or a misspelling) returns the closest saved or registered names
to confirm, then call again with the exact one; with no close match it lists
the known names.

For Python setup, ``sightkit_learn.models.offline_registry.load_model_definition``
takes the registry path and saved name and returns ``(DictConfig,
ModelProperties, metadata)``. Prep stops at this configuration handoff.
