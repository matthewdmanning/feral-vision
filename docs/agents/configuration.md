# Configuration

Use this guide when changing Hydra or model configuration.

## Training configuration selection

The generic container runner accepts the user's config directory and config
name and uses that Hydra configuration as written. It forwards only the
overrides its caller passes.
`feral-vision/conf/` holds the parameter files for the current options, not a
single mandatory experiment. Use `src/sightkit_learn/config/` as the contract;
Hydra composition produces an OmegaConf `DictConfig`.

The GPU deployment trains the recipe that preflight's `--config-name` selects
from `conf/runs/`, for example `detection`; it has no default recipe. The
recipe name is configuration, not environment, so Parameter Manager does not
hold it. See the
[training guide](../guide/training.rst) for configuration and output handling.

Component YAML files under `data/`, `model/`, `train/`, `inference/`,
`tracking/`, and `augmentation/` own concern-specific values; they are not
complete training configurations by themselves.

A required model architecture `location` must remain non-null so model
construction is reproducible. `location_type` says how to read it:
`import_path` (default; a dotted Python path such as `ultralytics.YOLO`), `url`
(a Hugging Face model page) or `hub_entrypoint` (a Torch Hub `hubconf.py`
function such as `resnet18`). The config contract test checks each location
against its type. The `details` block (`ArchitectureDetails`) records
architecture facts from the model inspector. Every model config must set
`details.in_channels`, the channel count of its training images; see
[Image channels](data.md#image-channels). Its other fields are optional: set
them only from what the provider documents. The size facts are
`input_size` and `min_input_size` (`[height, width]`), `size_divisor` (each side
must be a multiple of it), and `fixed_input_size` (true when the model accepts
only `input_size`). `check_image_size` in `sightkit_learn.models.architecture`
compares a square image size with them and names the broken rule; preflight
blocks on it. `image_mean` and `image_std` hold one value for each channel, for
pixels from 0 to 1. The built-in loader normalizes classification crops with them;
see [Built-in loader](training.md#built-in-loader). When the model
inspector does not match the library's own methods for a model, read the model's
official docs before anything else. Never find a requirement by trying values: a
model can accept a wrong size without an error. Copy the facts into `conf/model/*.yaml` by hand from `inspect_model` output, because
`save_model` drops comments and interpolations.

`model.architecture.output_size` sets the training head size as a map of named
sizes, for example `{classes: 2}` or `{classes: 1, keypoints: 12}`. Empty keeps
the source's pretrained head. Each source accepts only the names it can apply:
Ultralytics takes `classes` and `keypoints` (pose models only), Hugging Face
takes `classes` (sent as `num_labels`), and Torch Hub takes none (pass the
entrypoint's own arguments in `kwargs`). Legacy `num_classes` still loads as
`output_size.classes`; giving both with different values is an error.
`train.num_classes`, the dataset label count, is a separate setting.

`data.fit` selects how the built-in training loader makes each image
`data.image_size` square: `resize` (default), `pad`, or `crop_to_box`.
`data.crop_margin` is the `crop_to_box` border on each side, as a fraction of the
box size. `runs/detection` sets `pad`. Recipes with `train.dataloader` own their
transforms and ignore these settings. See
[Built-in loader](training.md#built-in-loader).

`train.seed` is the only seed of a training run: an integer, 0 by default, and
never `null`. It seeds Python, NumPy, and PyTorch before the model is built, and
separately the image order and worker seeds of the training loader. A custom
sampler in `train.dataloader` does not get the loader's generator, so give it
its own. The resolved config in the MLflow run records the seed. Equal seeds do not
promise equal results on another GPU or PyTorch version. See the
[training guide](../guide/training.rst).

Common training tasks, loss execution, prepared DataLoaders/collators, monitors,
and model-publication settings are declared in `config/schema.py` and selected
through Hydra. Standard task support must not require editing Python or writing
a callback. See [Hydra task execution](training.md#hydra-selects-common-task-execution)
and the [training guide](../guide/training.rst) for the supported fields and
native provider contracts. `model.architecture.kwargs` carries native
constructor/loading options; `tracking.serialization_format`, optional input
examples, and signatures control MLflow publication.

Inference uses the registered `InferenceConfig` schema. Set
`inference.model_uri`, then configure device, native load/forward options,
calling convention, and optional processors through Hydra. See the
[inference guide](../guide/inference.rst). A model URI is required only when
building inference; training recipes can leave it unset. Inference reads the
configured tracking URI without starting an experiment run.
`inference.dataloader` and optional `collate_fn` configure native prepared
dataset batches. `input_selector` and `target_selector` are Hydra callable
targets for labeled inference; paired batches need no selector configuration.
Training and inference share loader construction without imposing a custom
Dataset/Annotation representation. Select inference sampling/transforms
explicitly for the held-out Dataset.

## Deployment boundary

Hydra owns training behavior. Terraform and image-build configuration do not
belong in Hydra. GPU infrastructure is owned by `feral-vision/terraform/runs/training_vm/` and
the training image is owned by `feral-vision/deploy/Dockerfile.gcp` plus
`feral-vision/deploy/cloudbuild.training-image.yaml`.

Assume the selected data, model, DVC and config files already exist in Cloud
Storage. The generic training script does not version or publish inputs. The
training VM deployment consumes the upstream `dataset-artifact.json`
provenance record.
