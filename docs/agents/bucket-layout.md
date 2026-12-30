# Bucket layout

Every Cloud Storage path follows one rule:

~~~text
<config group>/<config name>/<instance>/
~~~

`<config group>` is a folder under [`feral-vision/conf/`](../../feral-vision/conf/)
and `<config name>` is a YAML file in it, without `.yaml`. Searching the
repository for a config name, such as `atrw_reid`, finds the config file and
every path it owns, such as `data/atrw_reid/v1/`.

Build these paths with [`sightkit_learn.storage_layout`](../../src/sightkit_learn/storage_layout.py),
never by hand. Bucket names and URIs stay out of the repository: they come
from `TRAINING_DATA_BUCKET_URI` and `TRAINING_OUTPUT_BUCKET_URI`.

## Dataset bucket

The dataset-only bucket, `TRAINING_DATA_BUCKET_URI`, holds inputs. Its
Terraform root is [`feral-vision/terraform/buckets/dataset/`](../../feral-vision/terraform/buckets/dataset/).

~~~folder
gs://{dataset bucket}/
├── acquisition/{acquisition config}/{source file}
├── data/{data config}/{version}/
│   ├── payload/
│   │   ├── images/
│   │   └── annotations/
│   └── dataset-artifact.json
├── model/{model config}/{checkpoint file}
└── dvc/
~~~

| Folder | Holds | Written by | Named after |
| --- | --- | --- | --- |
| `acquisition/{name}/` | Copies of raw source files, as listed in the config's `sources` | an operator, with `upload_file` from `sightkit_learn.google_cloud` | `conf/acquisition/{name}.yaml` |
| `data/{name}/{version}/` | One immutable Dataset Artifact version | `scripts/cloud/publish_dataset_artifact.sh` or `scripts/data/make_variant.py` for a corrected Variant, after DVC registration (see [Data](data.md#correct-a-dataset-to-fit-its-model)) | `conf/data/{name}.yaml` |
| `model/{name}/{file}` | Starting weights for training | `scripts/cloud/stage_model.py` | `conf/model/{name}.yaml` |
| `dvc/` | The DVC remote; DVC owns the layout inside it | `scripts/data/register.sh` (`dvc push`) | none |

- The publisher accepts only `data/{data config}/{version}`. The data config
  file must exist before you publish.
- A Dataset Variant is its own data config. For example,
  `conf/data/coco_animals_augmented.yaml` publishes to
  `data/coco_animals_augmented/{version}/`.
- `{version}` is a new label for each publication, such as `v1` or
  `2026-12-17`. Published objects are retained, so a version is never reused.
- Names use only letters, digits, `.`, `_` and `-`. A config name with a space
  cannot name a folder.
- Point DVC at the `dvc/` folder in the Git-ignored local config, on a CPU
  machine: `dvc remote add --local -d gcs "${TRAINING_DATA_BUCKET_URI%/}/dvc"`.
  DVC never runs on the GPU VM.

## Output bucket

The output bucket, `TRAINING_OUTPUT_BUCKET_URI`, holds everything a run
produces: model outputs, checkpoints, logs and the MLflow export. It must not be
the dataset bucket.

~~~folder
gs://{output bucket}/runs/{runs config}/data/{data config}/{version}/{run id}/
├── training-evidence.json
├── dataset-artifact.json
└── instances/{VM instance ID}/{attempt}/
    ├── console.log
    ├── resolved-config.yaml
    ├── history.json
    ├── {checkpoint}
    └── mlflow-export/
~~~

The dataset's own prefix, `data/{data config}/{version}`, sits between the run
recipe and the run ID. Runs of one recipe on different datasets, or on
different versions of one dataset, therefore land in different folders.
Searching for `data/atrw_reid/v1` finds the dataset and every run trained on it.
Each run ID is used once: preflight fails if any run folder already has it.
A run on an earlier `datasets/...` prefix keeps that whole path in the same
place.

Preflight sets the run deployment's `artifact_prefix` to
`{output bucket}/runs`. Terraform adds the recipe name from `--config-name`,
the run's `dataset_artifact_prefix`, and `{run id}`, and the VM adds one folder
per attempt. MLflow has no folder of its own: its export sits in
the attempt folder. Build the run folder with `storage_layout.run_prefix`. For a
manual `scripts/runs/cloud_train.sh` run, set `TRAINING_DATA_BUCKET_URI` to
`{output bucket}/runs/{runs config}/data/{data config}/{version}/{run id}`.

## Earlier paths

Objects written before this layout stay where they are and remain readable:

- `datasets/{source}/{split}/{artifact}/`: earlier Dataset Artifacts. The run
  deployment still accepts these prefixes.
- `models/pretrained/{checkpoint file}`: earlier staged weights.

Write nothing new under these folders.
