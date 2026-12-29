# GPU training VM

One self-contained Terraform root for a **single disposable GPU training VM**.
It consumes a Dataset Artifact already published to the dataset-only Cloud
Storage bucket. The root is reused only after the previous VM is removed; one
Terraform state never manages concurrent trainers.

## Fixed deployment shape

This root creates exactly one `n1-standard-4` VM with one NVIDIA T4, one NVMe
Local SSD, a 100 GB `pd-ssd` boot disk, and on-demand (`STANDARD`) scheduling. Shared IAM,
firewall, router, NAT, subnetwork, registry, bucket, and network resources are
not managed here.

The trainer reads an existing auto-mode VPC and receives an ephemeral external
IPv4 address for Artifact Registry and Cloud Storage egress. Existing firewall
policy may select the VM through `instance_tags`.

## Required variables

| Variable | Meaning |
| --- | --- |
| `run_id` | Scopes VM/evidence names; 3–40 characters. Also the `run_parameter` version to read |
| `run_config_name` | Hydra Run Recipe to train: the file name in `conf/runs/` without `.yaml`, such as `detection`. Preflight sets it from `--config-name` |
| `run_parameter` | Global Parameter Manager YAML parameter that holds the run settings |
| `project_id` | Project that owns the VM and `run_parameter` |
| `service_account_email` | Existing reviewed VM identity |
| `artifact_prefix` | Writable non-dataset `gs://<output bucket>/runs` prefix; Terraform adds `<recipe>/<dataset prefix>/<run_id>` |

## Run settings in Parameter Manager

Each run reads one version of `run_parameter`. The version ID is the `run_id`.
The version holds these keys:

| Key | Meaning |
| --- | --- |
| `training_image` | Digest-pinned canonical training image |
| `dataset_artifact_prefix` | `data/<data config>/<version>` prefix (or an earlier `datasets/...` prefix) holding payload + `dataset-artifact.json` |
| `dataset_manifest_generation` | Generation of the published `dataset-artifact.json`. Quote it: digits only |

Read `dataset_manifest_generation` from the published manifest, with the
placeholders replaced:

```bash
uv run --frozen python -c 'import sys; from sightkit_learn.google_cloud import create_service, get_object; print(get_object(create_service("storage", "v1"), sys.argv[1])["generation"])' \
  gs://DATASET_BUCKET/DATASET_ARTIFACT_PREFIX/dataset-artifact.json
```

To start a new run, add a version, then plan with the new `run_id`:

```bash
uv run --frozen python -I - RUN_ID run-settings.yaml <<'PY'
import base64, os, pathlib, sys

from sightkit_learn.google_cloud import create_service, execute

run_id, path = sys.argv[1:]
parent = f"projects/{os.environ['PROJECT_ID']}/locations/global/parameters/RUN_PARAMETER"
data = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
versions = create_service("parametermanager", "v1").projects().locations().parameters().versions()
execute(versions.create(parent=parent, parameterVersionId=run_id, body={"payload": {"data": data}}))
PY
```

The operator who runs `terraform plan` needs `parametermanager.parameterVersions.get`
on the project. Terraform reads the raw version, so `__REF__` links stay
unresolved and no secret value reaches state.

Machine/GPU/SSD shape are deliberately not variables. The Run Recipe is
Hydra configuration, so it is named on the preflight command and is not stored in
Parameter Manager.

## Data-versioning / training seam

Dataset versioning happens upstream. The GPU run does not initialize or run DVC.
The published Dataset Artifact is the input boundary:

1. preflight reads and parses `dataset-artifact.json` and records its SHA-256,
   and fails unless the payload is exactly the files and generations it lists;
2. the VM stages every payload file and the generation-pinned
   `dataset-artifact.json` onto Local SSD, and checks each file's SHA-256;
3. startup confirms that images exist and hashes the manifest;
4. MLflow lineage and `training-evidence.json` record the manifest SHA-256;
5. the exact manifest is copied to the run evidence prefix;
6. the container uploads every training output (checkpoint, MLflow store and
   artifacts, console log) every 30 seconds and at exit to
   `<artifact_prefix>/<dataset_artifact_prefix>/<run_id>/instances/<VM instance ID>/<attempt>/`.

A `.dvc` tracker or `dvc.lock` is not created, required, or uploaded by this GPU
workflow. Upstream dataset publication owns those concerns where applicable.

Staging assumes no annotation format. COCO JSON, per-image YOLO or VOC files, CSV
lists, masks, and class directories without annotation files all stage the
same way. The Run Recipe selects a reader that understands the format, and
preflight blocks a Dataset that the built-in loader cannot read. A
manifest without each file's `generation` and `sha256` is refused: publish that
Dataset again under a new version.

## Build the training image

There is one supported training image path:

```bash
scripts/cloud/build_training_image.sh \
  --project <project> \
  --region <region> \
  --repository <artifact-registry-repository> \
  --image feral-vision-gcp \
  --tag <immutable-build-tag> \
  --service-account <build-service-account-email>
```

The script builds `deploy/Dockerfile.gcp` through
`deploy/cloudbuild.training-image.yaml`, runs image checks before the
push, then prints the digest-pinned Artifact Registry reference required by
Terraform.

`--service-account` is required. Cloud Build runs the build as that
user-managed service account, passed as
`projects/<project>/serviceAccounts/<email>`. It is the build identity, not
the VM's `service_account_email`. Every flag except `--tag` can default from
`scripts/cloud/cloud.env.local` (see `cloud.env.example`); the service account
comes from `BUILD_SERVICE_ACCOUNT`. Flags override those defaults.

## Preflight and apply

Do not use `terraform apply` to discover configuration errors. Run preflight
with the exact deployment inputs:

```bash
uv run --frozen python terraform/preflight/preflight.py \
  --config-name detection --var-file /path/to/run.tfvars
```

Preflight verifies the canonical repository shape, Terraform syntax/schema and
saved plan, single-VM plan shape, GCP prerequisites, Dataset Artifact
manifest and payload, relevant quotas, and run-artifact
writeability. See [`../../preflight/README.md`](../../preflight/README.md).

Review the generated `deployment.tfplan`, then apply only through the generated
manifest:

```bash
scripts/runs/deploy_training_vm.sh \
  --manifest terraform/preflight/reports/<timestamp>/deployment-manifest.json
```

The launcher refuses a plan whose SHA-256 changed after preflight. It retains
serial output, polls terminal training evidence, and checks that the Dataset
Artifact manifest observed by the VM matches the preflight hash.

VM `RUNNING` status is not training success. `training-evidence.json` is the
terminal run record.

## Runtime checkpoints

The startup script logs major stages to the serial console:

- `startup`
- `mount_local_ssd`
- `verify_container_runtime`
- `authenticate_training_registry`
- `pull_training_image`
- `verify_dataset_artifact`
- `stage_dataset_payload`
- `verify_staged_dataset`
- `train`
- `done`

On failure, terminal evidence records `failed_stage` before being uploaded when
possible.

## Destroy

Container exit does not remove the VM. Removal is a Terraform lifecycle action
and requires a separately reviewed destroy plan:

```bash
terraform -chdir=terraform/runs/training_vm plan -destroy -out=destroy.tfplan
terraform -chdir=terraform/runs/training_vm show destroy.tfplan
terraform -chdir=terraform/runs/training_vm apply destroy.tfplan
```

## Terraform mocked-provider tests

The tests live in `terraform/tests/` and use a mocked provider:

```bash
terraform -chdir=terraform/tests init
terraform -chdir=terraform/tests test
```
