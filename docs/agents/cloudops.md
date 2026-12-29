# Cloud Operations

This is the canonical agent reference for cloud-service configuration, identity,
image builds, VM operations, and GPU training operations. For Terraform state,
plans, and lifecycle ownership, see [Terraform roots](../../.claude/agents/terraform-engineer/roots.md). See
[Data and ingestion](data.md) for dataset publication details.

## Training script scope

- **Assume the user's files have already been created in the storage bucket.**
  This includes data, model files, DVC files and configs. DVC is simple data
  versioning, like Git for data. Do not shoehorn DVC commands or functions into
  training: download the selected existing files with the Google Python clients,
  then use the library's training functions with the user's Hydra configuration.
- Start at the existing VM/container beachhead. Terraform and Docker setup are
  separate reference material, not steps to redesign for the training script.
- The script template must accept the user's files and configuration choices;
  do not fix a bucket, filename, dataset, model or task.
  `feral-vision/conf/` holds the parameter files for the current options. The contracts
  are defined in `src/sightkit_learn/config/` and loaded as OmegaConf `DictConfig`.
- Use the selected Hydra configuration as written. Add no overrides that change
  experiment values. `cloud_train.sh` forwards its arguments to Hydra;
  `container_train.sh` passes only `data.root` and `tracking.tracking_uri`.
- The training VM disappears at the end of the job. Checkpoints, logs, MLflow
  tracking metadata and model/config artifacts must survive outside it. If
  MLflow is local, export a consistent backend snapshot and its artifact files;
  a local tracking URI alone is not durable storage. Verify required exports
  before success and normal VM cleanup, and preserve diagnostics on failure.

The generic runner is
[`cloud_train.sh`](../../feral-vision/scripts/runs/cloud_train.sh), mirrored in
starter assets. Use the [training guide](../guide/training.rst) for the operator
workflow.

It captures stdout/stderr and exports outputs using the Storage SDK, with a
30-second pause between periodic exports and a verified final export after
success or failure. The destination is
`<TRAINING_DATA_BUCKET_URI>/instances/<numeric-instance-id>/<attempt-id>/`.
Relative output paths resolve in `RUN_OUTPUT_DIR`; configured absolute
checkpoint/local tracking paths are collected under `external/`, with their
original locations retained in `output-sources.json`.

`output-status.json` is uploaded after the other final outputs verify. Successful
training requires runner exit code zero and `training_exit_code: 0` in the
terminal record. Failed training still preserves diagnostics and available
outputs. Export failure requires keeping the VM and local files for recovery;
normal cleanup must wait for verified preservation. Forced VM destruction is
an accepted data-loss case.

The training image's entrypoint, `container_train.sh`, runs this runner.
Startup passes `CONFIG_NAME=runs/<run_config_name>` and sets
`TRAINING_DATA_BUCKET_URI` to the run folder in the output bucket.

## Cloud identity

Load the four shared training settings before running an operator command:

```bash
eval "$(uv run --frozen python feral-vision/scripts/resolve_project_id.py --export)"
source feral-vision/scripts/cloud/load_training_parameters.sh
load_training_parameters
```

Resolve the project first. The local provider reads Parameter Manager in
`PROJECT_ID`. The provider must export non-empty string values for
`TRAINING_DATA_BUCKET_URI`, `PROJECT_NAME`, `GCS_URI_PREFIX`, and `GCS_REGION`.
`GCS_REGION` describes the Cloud Storage bucket location; Artifact Registry
commands use their separately configured location.
`PROJECT_NAME` is the project's display name; resolve it to the Resource
Manager `projectId` before passing it as the project on an API request. Do not
compare that display name directly with Terraform's `project_id`. Checking a
bucket by `TRAINING_DATA_BUCKET_URI` does not validate the project identifier
passed on requests.

Cloud operations require Application Default Credentials (ADC) with the
required service roles; `GCP_API_KEY` is not an identity credential for
Terraform or Compute Engine. A Claude Code cloud session needs no setup: its
agent proxy signs requests. On a person's own computer, ADC is set up once by
that person with `gcloud auth application-default login`. That login is the
only Google Cloud CLI command in this repository's workflows; agents never run
it.

### Google Cloud access from code

Python code reads and writes Google Cloud through
[`sightkit_learn.google_cloud`](../../src/sightkit_learn/google_cloud.py):
Google API clients with Application Default Credentials (ADC). Never call the
Google Cloud CLI from code or agent steps. Test API calls with
`HttpMockSequence`.

Get every Google client from that module: `create_service` for discovery
clients, `storage_client` for `google.cloud.storage.Client`. Do not call
`google.auth.default()` or `storage.Client()` directly. Both helpers take
credentials from `default_credentials`:

| Where the code runs | Credentials | Project |
| --- | --- | --- |
| Claude Code cloud session: `CLOUDSDK_AUTH_ACCESS_TOKEN` holds the `proxy-…` placeholder and `GOOGLE_APPLICATION_CREDENTIALS` is unset | None. Requests go out unauthenticated, and the agent proxy adds the service account's authorization for Google API hosts. No key enters the session. | `PROJECT_ID`, from the cloud environment's variables. Missing or empty is an error. |
| Anywhere else: local, VM, container | ADC, unchanged | ADC |

The deployment preflight's `application_default_credentials` check still calls
`google.auth.default()` directly, because it checks the credentials that
Terraform's Google provider will use, not the Python clients.

| Code | Access | Reason |
| --- | --- | --- |
| `resolve_project_id.py`, `cloud/check_training_image.py`, `cloud/stage_model.py`, `cloud_preflight.py`, `runs/wait_for_training.py` (called by `runs/deploy_training_vm.sh`), `terraform/preflight/preflight.py`, the Artifact Registry reads in `cloud/build_training_image.sh` | Python API clients, ADC | Issue #90. |
| Local provider `cloud/load_training_parameters.local.sh` (gitignored) | `render_parameter`, ADC | The project comes from `PROJECT_ID` or `GOOGLE_CLOUD_PROJECT`. The ADC quota project can name a different project. |
| `cloud/submit_cloud_build.py` (called by `cloud/build_training_image.sh`) | Cloud Build, Cloud Storage, and Cloud Logging Python clients | It packs the files Git does not ignore into a `.tar.gz`, uploads it to the source bucket, creates the build, waits for it, and prints the build log. |
| VM startup `trainer_startup.sh.tftpl`, on the VM host | Standard-library Python at `/usr/bin/python3` and the metadata server's access token | The Deep Learning VM image lists no Google client library. The host only signs Docker in to Artifact Registry and uploads the evidence file. Ubuntu 22.04 cloud images ship `python3` (3.10); startup checks `/usr/bin/python3` before its first Google call. |
| VM startup `trainer_startup.sh.tftpl`, in the training container | `/workspace/.venv/bin/python -m sightkit_learn.data.stage_dataset_artifact`, Cloud Storage client, ADC from the VM service account | Verifies and stages the Dataset Artifact with parallel downloads. |
| `deploy/cloudbuild.*.yaml` | Google builder images | Submit them with `cloud/submit_cloud_build.py`. |

## Canonical GPU training path

There is one supported GPU training path:

~~~text
feral-vision/conf/runs/<recipe>.yaml
        |
feral-vision/deploy/Dockerfile.gcp
        |
feral-vision/deploy/cloudbuild.training-image.yaml
        |
feral-vision/scripts/cloud/build_training_image.sh
        |
digest-pinned Artifact Registry image
        |
feral-vision/terraform/preflight/preflight.py
        |
feral-vision/terraform/runs/training_vm/
        |
feral-vision/scripts/runs/deploy_training_vm.sh
~~~

Do not add a run-specific training Dockerfile, duplicate Run Recipe, alternate
image-build dispatcher, or sibling Terraform root for the same one-VM training
job. The deployment preflight fails if any of them appears.

## Dataset Artifact boundary

Cloud data operations and GPU training share one explicit boundary: the
published Dataset Artifact. Training derives all input paths from one
`dataset_artifact_prefix`; it must not search for images or annotations across
bucket prefixes.

The training-facing layout is below; [Bucket layout](bucket-layout.md) has
every folder in both buckets:

~~~folder
gs://<dataset-bucket>/data/<data config>/<version>/
├── payload/
│   ├── images/
│   └── annotations/
└── dataset-artifact.json
~~~

Upstream publication may maintain additional DVC metadata. That is not part of
the GPU runtime. Do not remove or redesign upstream DVC behavior while
working on GPU deployment without an explicit task to do so.

For GPU training, `dataset-artifact.json` is the provenance record. Preflight
reads it at the generation pinned by `dataset_manifest_generation`, records its
SHA-256, and checks that the stored payload is exactly the files and generations
it lists. It then checks that they fit the recipe and its model; see
[Dataset, recipe, and model fit](data.md#dataset-recipe-and-model-fit). The VM stages the
whole payload and exact manifest onto Local SSD, checks each file's SHA-256,
re-hashes the manifest, and passes that hash into the training container.
MLflow and terminal evidence record the same hash.

The GPU VM must **not** initialize DVC, run `dvc add`/`dvc repro`, require a
newly generated `dvc.lock`, or manufacture replacement dataset lineage. A
failure at the data-versioning/training seam is a malformed/missing published
artifact, a changed manifest hash, or a missing pinned object generation.

## Training image

The canonical image is [`feral-vision/deploy/Dockerfile.gcp`](../../feral-vision/deploy/Dockerfile.gcp).
It starts from a digest-pinned NVIDIA CUDA 13 base and installs the locked
project environment. The lock currently pins PyTorch 2.12.1 with CUDA 13
user-space dependencies, including cuDNN; do not add a second cuDNN runtime to
the base image. The image has no Google Cloud CLI; it reaches Google through
the locked Python clients. It uses
[`feral-vision/scripts/runs/container_train.sh`](../../feral-vision/scripts/runs/container_train.sh) as
its entrypoint.

The CUDA major in the Dockerfile and the CUDA major in the PyTorch lock must
match. Change both together. The preflight
fails if a second training Dockerfile, Run Recipe, or container entrypoint
appears.

The Compute Engine host uses Google's current PyTorch 2.9 / CUDA 12.9 Deep
Learning VM family with NVIDIA driver 580. CUDA 13 applications are supported
on driver family 580 through NVIDIA CUDA minor-version compatibility. Startup
must still prove the actual host driver and in-container CUDA visibility before
training begins; documentation is not a substitute for that runtime gate.

### Check for an existing image first

**STOP. Before you write "the image is not built", and before you start a build,
run the check.** Artifact Registry is the only source of truth; memory, notes,
and local files are not.

```bash
eval "$(uv run --frozen python feral-vision/scripts/resolve_project_id.py --export)"
source feral-vision/scripts/cloud/load_training_parameters.sh
load_training_parameters
uv run --frozen python feral-vision/scripts/cloud/check_training_image.py \
  --project "$PROJECT_ID" --region us-east4 \
  --repository feral-docker --image feral-vision-gcp
```

`resolve_project_id.py` fails unless `PROJECT_NAME` matches exactly one active
project. It prints only a masked ID. Both scripts use Application Default
Credentials (see [Google Cloud access from code](#google-cloud-access-from-code)).

The command is read-only. It lists every push of the image and prints the
newest digest-pinned reference. It does not determine compatibility or whether
a build is needed from image age or repository commit timestamps.

| Result | Meaning | Action |
| --- | --- | --- |
| exit 1, `NO IMAGE FOUND` | No push exists. | Obtain approval for a build. |
| exit 0, `IMAGE EXISTS` | An image exists. | Verify the selected digest against the run requirements. |

Run the check again after every build. An existing image is not a rebuild
request merely because repository files changed later.

Build the image only through
[`feral-vision/scripts/cloud/build_training_image.sh`](../../feral-vision/scripts/cloud/build_training_image.sh),
which submits [`feral-vision/deploy/cloudbuild.training-image.yaml`](../../feral-vision/deploy/cloudbuild.training-image.yaml).
Cloud Build must confirm the required image files exist before push. The build
also runs `docker image inspect` before the push to confirm Linux/amd64 and the
canonical entrypoint. The GPU
training suite `scripts/runs/check_training_e2e.sh` runs in the pre-push Docker
build (`tools/docker_container_tests.sh`). It uses the canonical
entrypoint/recipe and checks COCO loading, training losses, a checkpoint, and
MLflow completion. The build script resolves the pushed image digest and prints the digest-pinned
reference consumed by Terraform.

Cloud Build image construction is distinct from GPU training. A successful
push plus an immutable digest is a prerequisite; a mutable tag is never a
Terraform training input.

Dataset acquisition/publication images such as `feral-vision/deploy/dataset-publisher/Dockerfile` or
`Dockerfile.dataset-acquire` are separate upstream responsibilities. Do not use the
GPU training image for those jobs, and do not infer that their DVC behavior
belongs in the GPU runtime.

## Artifact Registry pull authentication

A VM service account with Artifact Registry Reader permission and
`cloud-platform` scope authorizes access, but a Docker client must still be
configured to authenticate to the registry. Before the first `docker pull`, VM
startup derives the registry hostname from the digest-pinned image reference,
reads the VM service account's access token from the metadata server, and
passes it to `docker login --username oauth2accesstoken --password-stdin`.

Do not remove this as redundant IAM setup. IAM/scopes answer whether the VM may
read the image; the Docker login answers how the Docker client presents those
short-lived credentials. The token lasts about an hour, so the login runs
right before the pull.

## Deployment and runtime checkpoints

Run [`feral-vision/terraform/preflight/preflight.py`](../../feral-vision/terraform/preflight/preflight.py)
before every GPU apply. It validates the canonical repository path, the
recipe's [image channels](data.md#image-channels), Terraform,
the saved plan, GCP prerequisites, Dataset Artifact manifest/hash, quotas, and
run-artifact writeability. A passing run emits `deployment-manifest.json` with
the SHA-256 of the exact saved plan.

Apply through [`feral-vision/scripts/runs/deploy_training_vm.sh`](../../feral-vision/scripts/runs/deploy_training_vm.sh).
The launcher rejects a modified plan, records Terraform outputs, confirms the
instance reached `RUNNING`, collects serial output, and waits for terminal
`training-evidence.json`.

VM startup logs explicit checkpoints for Local SSD mount, host Docker/Python/
NVIDIA runtime visibility, Artifact Registry authentication, image pull,
Dataset Artifact verification/staging, manifest validation, in-container CUDA
visibility, and training. VM creation or `RUNNING` status is not training
success.

The VM remains Terraform-owned after container exit. Removal requires a
separately reviewed Terraform destroy plan.

[`feral-vision/scripts/cloud_preflight.py`](../../feral-vision/scripts/cloud_preflight.py) is a
diagnostic tool for an already-running VM. It is not a second required gate in
the automatic startup path, because the startup script owns the pre-training
runtime gates.

## MLflow evidence

The resolved training config is logged to MLflow. Dataset lineage is the exact
`dataset-artifact.json` used by the run plus its SHA-256, not a GPU-generated
DVC tracker. The startup script also preserves the exact manifest and terminal
training evidence under the operational run artifact prefix.

A local SQLite tracking URI is allowed for the one-VM job. If a remote tracking
service is configured, use an approved HTTPS endpoint. MLflow artifacts belong
in the operational artifact location, never the dataset-only bucket.

## Cloud verification status

Do not treat “has not been validated” as a permanent blocker. Run the documented
preflight or service verification and report the concrete failed checkpoint.
Do not weaken or bypass a blocking check merely to advance deployment.
