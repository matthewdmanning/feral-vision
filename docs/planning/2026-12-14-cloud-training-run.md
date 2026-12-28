# Cloud training run workflow

Status: planned, not run. This workflow adds no new scripts, Dockerfiles, Run
Recipes, or Terraform roots. Each step calls an existing repository resource;
step 2 reuses the Hydra compose call from `run_outputs.py`.

## Scope

Start one GPU training run on Compute Engine for a **selected Hydra
config**. The files in `feral-vision/conf/` are examples, not the required
config ([training guide](../guide/training.rst)). The workflow reads the data
flow from the selected config with Hydra's compose API, then verifies that
every input it names already exists in Cloud Storage. Data is assumed to be
in the bucket already; this workflow checks it and never uploads it. The run
ends with terminal `training-evidence.json` and a reviewed Terraform destroy.

Authoritative references: [Cloud Operations](../agents/cloudops.md),
[detection root README](../../feral-vision/terraform/runs/detection/README.md),
[preflight README](../../feral-vision/terraform/preflight/README.md), and
[training guide](../guide/training.rst). If this plan disagrees with them,
they win.

## Resources used

| Stage | Existing resource |
| --- | --- |
| Selected config | `CONFIG_DIR` + `CONFIG_NAME`, as `cloud_train.sh` takes them; `feral-vision/conf/` holds examples |
| Config reader | Hydra `initialize_config_dir` + `compose`, as in `feral-vision/scripts/runs/run_outputs.py` (`train`) |
| Model weight staging | `feral-vision/scripts/cloud/stage_model.py` (Ultralytics model configs to `TRAINING_DATA_BUCKET_URI`) |
| Container runner | `scripts/runs/container_train.sh` → generic `scripts/runs/cloud_train.sh` |
| Docker image definition | `feral-vision/deploy/Dockerfile.gcp`, entrypoint `scripts/runs/container_train.sh` |
| Local Docker tests | `tools/docker_container_tests.sh` (also the pre-push hook) |
| Image existence check | `feral-vision/scripts/cloud/check_training_image.py` |
| Image build | `feral-vision/scripts/cloud/build_training_image.sh` → `deploy/cloudbuild.training-image.yaml` |
| Shared settings | `feral-vision/scripts/cloud/load_training_parameters.sh` + gitignored `load_training_parameters.local.sh` |
| Run settings | Parameter Manager parameter `run_parameter`, version = `run_id` |
| Infrastructure | Terraform root `feral-vision/terraform/runs/detection/` (one T4 VM, local state) |
| Terraform offline tests | `feral-vision/terraform/tests/` and `terraform/tests/check_startup.sh` |
| Deployment gate | `feral-vision/terraform/preflight/preflight.py` |
| Apply and monitor | `feral-vision/scripts/runs/detection.sh` |

## Roles

- **Operator (the user):** runs every command that needs Google Cloud
  credentials, Docker with a GPU, or approval for billed work.
- **`google-cloud-engineer` agent:** live read checks and approved writes.
- **`terraform-engineer` agent:** HCL changes and diagnosis of a failed
  preflight, apply, or run from its report.

The cloud session has no Google credentials or Terraform. Run the cloud steps
on the operator's computer, or through a Remote Control session there.

## Prerequisites (one-time)

1. Tools: `gcloud`, Terraform 1.16+ (validated 1.16.6, Google provider 8.7.0),
   Python 3, `uv`, and Docker. A GPU host is needed only for the Docker e2e test.
2. Authentication:

   ```bash
   gcloud auth login && gcloud auth application-default login
   ```

3. Repository-root `.env.local` (gitignored) sets `TRAINING_DATA_BUCKET_URI`
   and `TRAINING_OUTPUT_BUCKET_URI` as bucket-only `gs://` URIs.
4. `feral-vision/scripts/cloud/load_training_parameters.local.sh` exports
   `TRAINING_DATA_BUCKET_URI`, `PROJECT_NAME`, `GCS_URI_PREFIX`, `GCS_REGION`.
5. `feral-vision/scripts/cloud/cloud.env.local` copied from
   `cloud.env.example` and filled in.
6. An existing VM service account, Parameter Manager parameter, and a
   published Dataset Artifact whose `dataset-artifact.json` lists each payload
   file's `generation` and `sha256`. Any annotation format is accepted.
7. Enabled APIs in the project: Compute Engine, Artifact Registry, Cloud
   Build, Cloud Storage, and Parameter Manager (`parametermanager.googleapis.com`).
8. Per the repository's `gcloud` skill, run `gcloud help <command>` for each
   leaf command below before first use. None of these commands supports
   `--dry-run` or `--validate-only`.

## Workflow

Run from the repository root unless a step says otherwise.

### 1. Load settings and resolve the project ID

```bash
source feral-vision/scripts/cloud/load_training_parameters.sh && load_training_parameters && set -a && . feral-vision/scripts/cloud/cloud.env.local && set +a
eval "$(uv run --frozen python feral-vision/scripts/resolve_project_id.py --export)"
```

Stop unless `Project resolved:` prints. The script fails unless exactly one
active project matches `PROJECT_NAME`, and it shows only a masked ID.

### 2. Read the data flow from the selected config (local, read-only)

No repository script lists a config's inputs, so this step reuses the same
compose call that `run_outputs.train` makes on the VM. Set `STAGED_ROOT` to the
container's dataset path (`dataset_container_mount_dir`, default
`/data/dataset-artifact`); the VM applies the same `data.root` override.

```bash
export CONFIG_DIR="$PWD/feral-vision/conf" CONFIG_NAME=runs/detection STAGED_ROOT=/data/dataset-artifact
uv run --frozen --no-sync python - <<'PY' | tee config-inputs.tsv
import os
import re

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from sightkit_learn.config.store import register_configs

register_configs()
root = os.environ["STAGED_ROOT"]
with initialize_config_dir(config_dir=os.environ["CONFIG_DIR"], version_base=None):
    cfg = compose(config_name=os.environ["CONFIG_NAME"], overrides=[f"data.root={root}"])
file_like = re.compile(r"\.(pt|pth|json|ya?ml|db|txt|csv|safetensors|onnx)$")


def walk(node, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, f"{key}.{k}" if key else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{key}[{i}]")
    elif isinstance(node, str) and ("/" in node or file_like.search(node)):
        yield key, node


for key, value in walk(OmegaConf.to_container(cfg, resolve=True)):
    kind = "dataset" if value.startswith(root) else "other"
    print(f"{kind}\t{key}\t{value}")
PY
```

Replace `CONFIG_DIR` and `CONFIG_NAME` with the selected config. A compose
error here would also fail on the VM; fix it before spending money. Classify
each `other` row by hand:

- **Dataset paths outside `STAGED_ROOT`** will not exist on the VM. Rewrite
  them relative to `${data.root}`.
- **Model weights** (e.g. `model.architecture.id`, `model.weights`): an
  Ultralytics ID downloads at run time; local files must be staged with
  `stage_model.py`.
- **Outputs** (checkpoint paths, `tracking.tracking_uri`) are written, not
  read. Terraform's `mlflow_tracking_uri` overrides the tracking URI.

Example output for the current example config `runs/detection`:

```text
dataset	data.root	/data/dataset-artifact
other	model.architecture.id	yolo11n.pt
other	train.best_model_path	models/registry/best.pt
other	tracking.tracking_uri	sqlite:///mlflow.db
```

Reading the config is not enough to prove it can load the data. For example,
`runs/detection` cannot read COCO JSON (see "Example config check" below).

### 3. Check for an existing training image (read-only)

```bash
uv run --frozen python feral-vision/scripts/cloud/check_training_image.py --project "$PROJECT_ID" --region "$GCP_REGION" --repository "$ARTIFACT_REPOSITORY" --image "$TRAINING_IMAGE_NAME"
```

- `IMAGE EXISTS` (exit 0): verify the printed digest supports the run's
  entrypoint and runtime. Image age is not a rebuild reason. Skip to step 5
  unless the config note below says otherwise.
- `NO IMAGE FOUND` (exit 1): continue to step 4.

The config is baked into the image (`COPY feral-vision/conf/`). Run settings
cannot change it. The VM overrides only `data.root` and
`tracking.tracking_uri`. The Terraform/Docker path always composes
`runs/detection`: `container_train.sh` sets `CONFIG_NAME=runs/detection`, and
preflight fails if a second Run Recipe appears. To run a different config on
this path, make it `feral-vision/conf/runs/detection.yaml` (with its component
files), then build a new image in step 4. The same applies when any file under
`feral-vision/conf/` changed since the selected image was built.

### 4. Test and build the Docker image (only if needed)

Billed Cloud Build run. Get approval first.

Local Docker tests (prompts for approval; the GPU e2e needs an NVIDIA host):

```bash
sh tools/docker_container_tests.sh
```

Build and push from a clean checkout, with a new immutable tag:

```bash
feral-vision/scripts/cloud/build_training_image.sh --project "$PROJECT_ID" --region "$GCP_REGION" --repository "$ARTIFACT_REPOSITORY" --image "$TRAINING_IMAGE_NAME" --tag "$(git rev-parse --short HEAD)" --service-account "$BUILD_SERVICE_ACCOUNT"
```

Stdout's last line is the digest-pinned reference. Run step 3 again to
confirm it.

### 5. Verify the config's data exists in Cloud Storage (read-only)

The VM stages `<bucket>/<dataset_artifact_prefix>/payload/` to `STAGED_ROOT`.
So each `dataset` row from step 2 must exist at the same relative path under
`payload/`. Replace `DATASET_ARTIFACT_PREFIX` with the reviewed `datasets/...`
prefix:

```bash
PAYLOAD="${TRAINING_DATA_BUCKET_URI%/}/DATASET_ARTIFACT_PREFIX/payload"
while IFS=$'\t' read -r kind key path; do [ "$kind" = dataset ] || continue; rel="${path#"$STAGED_ROOT"}"; if gcloud storage ls "$PAYLOAD${rel:-/}" --format="value(url)" > /dev/null; then echo "OK: $key -> $PAYLOAD${rel:-/}"; else echo "MISSING: $key -> $PAYLOAD${rel:-/}"; fi; done < config-inputs.tsv
```

Any `MISSING` line blocks the run. Then read the generation of the published
manifest, which VM startup and preflight require regardless of config.

```bash
gcloud storage objects describe "${TRAINING_DATA_BUCKET_URI%/}/DATASET_ARTIFACT_PREFIX/dataset-artifact.json" --format="value(generation)"
```

Record the printed number as `dataset_manifest_generation`. Review the manifest.
It must list every payload file; preflight fails if the stored payload differs:

```bash
gcloud storage cat "${TRAINING_DATA_BUCKET_URI%/}/DATASET_ARTIFACT_PREFIX/dataset-artifact.json"
```

`gcloud storage ls -a` is for versioned buckets; the dataset bucket has
versioning off, so use `objects describe` here.

### 6. Create the run settings version

Write `run-settings.yaml` (do not commit it):

```yaml
training_image: REGION-docker.pkg.dev/PROJECT/REPOSITORY/IMAGE@sha256:DIGEST
dataset_artifact_prefix: datasets/SOURCE/SPLIT/ARTIFACT
dataset_manifest_generation: "GENERATION"
```

Choose a new `run_id` and publish it. It must match
`^[a-z]([a-z0-9-]{1,38}[a-z0-9])$` (e.g. `run-20261214-a`). Version IDs must be
unique within the parameter, so each run needs a new `run_id`. Terraform reads
the version from `project_id`, so create it there:

```bash
gcloud parametermanager parameters versions create RUN_ID --parameter=RUN_PARAMETER --location=global --project="$PROJECT_ID" --payload-data-from-file=run-settings.yaml
```

### 7. Write the Terraform variables file

`feral-vision/terraform/runs/detection/run.tfvars` (gitignored):

```hcl
run_id                = "RUN_ID"
run_parameter         = "RUN_PARAMETER"
project_id            = "PROJECT_ID"
bucket_project_id     = "DATASET_BUCKET_PROJECT_ID"
service_account_email = "TRAINER_SA@PROJECT_ID.iam.gserviceaccount.com"
```

`bucket_project_id` is required (no default) and names the project that owns
the dataset bucket. Preflight passes `-input=false`, so a missing required
variable fails the plan. Preflight sets `bucket_name` and `artifact_prefix`
from `.env.local`, overriding this file. `zone` defaults to `us-east4-c`.

### 8. Offline Terraform checks

From `feral-vision/`:

```bash
terraform -chdir=terraform/tests init && terraform -chdir=terraform/tests test
```

`terraform/tests/check_startup.sh` also needs `TF_VAR_test_gcs_uri_prefix`
set (for example `gs://`) before it runs.

### 9. Preflight

From `feral-vision/`:

```bash
uv run --frozen python terraform/preflight/preflight.py --var-file terraform/runs/detection/run.tfvars
```

Any `FAIL` blocks the run. Send the report directory to the
`terraform-engineer` agent for diagnosis. Never downgrade a check to pass.

### 10. Review the saved plan

From `feral-vision/`. `-chdir` resolves relative paths from the new
directory, so pass the plan as an absolute path:

```bash
terraform -chdir=terraform/runs/detection show "$PWD/terraform/preflight/reports/TIMESTAMP/deployment.tfplan"
```

Expect exactly one VM create and nothing else. Do not run `terraform plan`
again between review and apply.

### 11. Apply and monitor

Billed GPU VM. Get approval first. From `feral-vision/`:

```bash
scripts/runs/detection.sh --manifest terraform/preflight/reports/TIMESTAMP/deployment-manifest.json
```

The launcher rejects a changed plan, then waits for terminal evidence.
`RUNNING` is not success. Startup stages: `mount_local_ssd`,
`pull_training_image`, `verify_dataset_artifact`, `stage_dataset_payload`,
`verify_staged_dataset`, `train`, `done`.

### 12. Verify the result

Success requires launcher exit 0 and `training_exit_code: 0` in
`training-evidence.json`. Outputs are under
`<artifact_prefix>/<run_id>/instances/<instance-id>/<attempt>/`. The manifest
SHA-256 observed by the VM must match `deployment-manifest.json`.

On failure, read `failed_stage` in the evidence and the serial log. Keep the VM
until outputs are verified.

### 13. Destroy the VM

Only after outputs are verified. A destroy plan still evaluates every
required variable and refreshes the data sources, including the
Parameter Manager version for `run_id`. Pass the same inputs preflight used.
From `feral-vision/`:

```bash
set -a && . ../.env.local && set +a && DATASET_BUCKET="${TRAINING_DATA_BUCKET_URI#gs://}" && terraform -chdir=terraform/runs/detection plan -destroy -input=false -var-file=run.tfvars -var "bucket_name=${DATASET_BUCKET%/}" -var "artifact_prefix=${TRAINING_OUTPUT_BUCKET_URI%/}/runs/detection" -out=destroy.tfplan && terraform -chdir=terraform/runs/detection show destroy.tfplan
```

`run.tfvars` and `destroy.tfplan` resolve inside the root because of
`-chdir`. Expect exactly one VM destroy.

Review it, then:

```bash
terraform -chdir=terraform/runs/detection apply destroy.tfplan
```

## Open decision: which config path

The repository has two existing ways to run a config:

1. **Terraform + Docker (this workflow).** Preflight, evidence, and destroy
   are built in. It runs only `runs/detection`, baked into the image.
2. **Generic runner `cloud_train.sh`.** It takes any `CONFIG_DIR` and
   `CONFIG_NAME`, but the detection Terraform root does not select it, and
   its inputs must be downloaded first ([training guide](../guide/training.rst)).

Running arbitrary configs through Terraform would need a change to
`container_train.sh` or the Terraform root. That is outside this plan.

## Known blockers before the first run

From [`ACTION_ITEMS.md`](../../ACTION_ITEMS.md):

- **Annotation format.** Variant materialization emits per-image YOLO `.txt`
  labels. Preflight and startup accept any annotation format, but the Run Recipe
  must select a reader for it. The same small Artifact must pass preflight,
  staging, loading, and one batch.
- **Docker and GPU checks.** Results of `tools/docker_container_tests.sh` and the
  `sm_75` check on a T4 host are not yet recorded.
- **Bucket configuration.** `TRAINING_DATA_BUCKET_URI` has not been verified
  against the resolved project.

## Example config check: `runs/detection`

This applies only when the current example config is selected. Composed
locally on 2026-12-14 with the VM's two overrides
(`data.root`, `tracking.tracking_uri=sqlite:////data/mlflow.db`):

| Group | Selected file | Values that matter to the run |
| --- | --- | --- |
| `data` | `coco_animals_augmented` | `root` overridden; `image_size: 640`; `class_similarity` length 2 |
| `model` | `yolo11n_binary` | Ultralytics `yolo11n.pt`, `num_classes: 2` |
| `train` | `binary_detection` | `epochs: 50`, `batch_size: 32`, `num_workers: 0`, `device: cuda`, `num_classes: 2`, `dataloader: null` |
| `tracking` | `mlflow` | URI overridden by Terraform `mlflow_tracking_uri` |
| `augmentation` | `standard` | `ops: []` (no augmentation at train time) |
| `inference` | `local` | Not used by training |

`num_classes` agrees across `model`, `train`, and `class_similarity`.

**Blocker: the recipe cannot load the staged payload.**
`train.dataloader` is null, so `build_dataloader` falls back to
`AnnotationDataset(DatasetSource(data.root))`. That reader matches one
annotation file per image stem, so it cannot read a COCO JSON Dataset. VM
startup stages the payload as published. A local reproduction with one image
and one `instances.json` raised:

```text
FileNotFoundError: no annotation matching image stem '1' in .../annotations
```

With this example config, the run would fail at the `train` stage after the
VM is billed. This is the `ACTION_ITEMS.md` annotation blocker, confirmed
against this config.

Swapping in a COCO reader alone does not fix it. With an Ultralytics model and
`task: detection`, `_loss_mode` resolves to `detection_giou`, whose
`collate_detection` requires `BBoxAnnotation` samples with YOLO boxes
([training.md](../agents/training.md)). `CocoDetection` +
`wrap_dataset_for_transforms_v2` yields target dictionaries for
`collate_vision` ([dataset guide](../guide/dataset.rst)), which that path
cannot read. Existing options:

1. **Convert to binary YOLO labels.** `feral-vision/scripts/coco_detection.py`
   (`convert_coco_cat_vs_not_cat_detections`) maps COCO animals to cat (0)
   and not-cat (1). The current recipe and fallback loader then work. Preflight
   and VM startup accept these labels once the Dataset is published with them.
2. **Native COCO loader.** Set `train.dataloader` to `CocoDetection` with
   `collate_vision`, plus a `train.loss_mode` whose loss accepts target
   dictionaries. This changes the recipe's loss path and the class mapping.

Either way, rebuild the image afterwards.

## Documentation drift found

- `ACTION_ITEMS.md` names `scripts/docker_container_tests.sh`; the file is
  `tools/docker_container_tests.sh`.
- The detection README's build example uses `--image feral-vision-training`.
  `cloud.env.example` and Cloud Operations use `feral-vision-gcp`. (Its
  missing `--service-account` flag was fixed on 2026-12-14.)
- The detection README's required-variables table omits `bucket_project_id`.
- The preflight README's `terraform -chdir=... show terraform/preflight/...`
  command resolves the plan path inside the root, so the file is not found.
- The detection README's destroy commands pass no variables. Terraform then
  prompts for each required variable, or fails under `-input=false`.

## Done when

- Step 12 shows `training_exit_code: 0` and a matching manifest SHA-256.
- Outputs are verified in the output bucket.
- The destroy plan is reviewed and applied.
