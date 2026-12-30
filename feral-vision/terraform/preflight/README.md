# Terraform GPU deployment preflight

This directory contains the **pre-deployment** gate for the canonical single-VM
GPU training job. It runs before `terraform apply`. It needs no local Docker.
It never creates a GPU VM. It never applies Terraform. With
`--variant-dvc-repo` and `--variant-run-id` it may also change its output: it corrects
a Dataset that breaks `model.details`, registers the Variant with DVC, publishes it,
and creates a run-settings version, then fails so you repeat it with the new `run_id`.

## What it catches

The harness fails before apply for repository or deployment drift including:

- more than one training Run Recipe, training `Dockerfile.gcp`, or container
  training entrypoint;
- GPU startup paths that reintroduce DVC commands or `dvc.lock` gates;
- a recipe whose model config does not declare a valid
  `details.in_channels`, the channel count of every training image;
- a recipe whose task, class count, or image size does not fit its model, and a
  Dataset whose annotation type or class count does not fit the recipe. See
  [Dataset, recipe, and model fit](../../../docs/agents/data.md#dataset-recipe-and-model-fit);
- malformed or unformatted Terraform;
- rendered startup Bash syntax errors, unsafe input quoting, and Dataset mounts
  that escape the SSD or disagree with the container bind mount;
- provider initialization or schema validation failures;
- plans that unexpectedly update, replace, or destroy infrastructure;
- plans that manage anything other than the single disposable training VM;
- invalid Compute Engine name length;
- unexpected machine, GPU, Local SSD, scheduling, network, or OAuth-scope shape;
- missing project, zone, machine type, GPU type, auto-mode VPC, or service account;
- unresolved Deep Learning VM image family;
- missing or mutable training image instead of an Artifact Registry digest;
- unreadable or malformed `dataset-artifact.json`;
- a dataset payload with missing, replaced, or unlisted files compared with the
  pinned `dataset-artifact.json`, or with no images;
- with a configured `train.dataloader`, image files whose sizes or channels break
  a fact of `model.details`. With the flags above, preflight corrects it; without
  them the message names `scripts/data/make_variant.py`;
- an image with two annotation files of the same type, when the built-in loader
  would read both;
- insufficient observable CPU/GPU/external-IP/Local-SSD quota;
- inability to write durable run evidence;
- a selected image digest that does not exist in Artifact Registry.
  Preflight never pulls images or model weights.

Cloud capacity can still disappear between preflight and apply. Passing
preflight establishes that the reviewed deployment is internally coherent and
known prerequisites are present; it is not a GPU reservation.

## Dataset seam

The Dataset Artifact is versioned upstream. GPU preflight consumes, parses, and
hashes the published `dataset-artifact.json`; it does not generate a DVC lock or
re-version the dataset. The resulting manifest SHA-256 is written into
`deployment-manifest.json` and later compared with the manifest actually staged
by the VM.

## Run

From the `feral-vision/` production folder:

Terraform resolves through `PATH`. Preflight reads Google Cloud through the
Python API clients in `sightkit_learn.google_cloud` with Application Default
Credentials, the same credentials the Terraform Google provider uses. See
[Google Cloud access from code](../../../docs/agents/cloudops.md#google-cloud-access-from-code)
for how ADC is set up.
Run preflight with the project environment (`uv run --frozen python ...`).

Preflight reads `TRAINING_DATA_BUCKET_URI` from the repository-root `.env.local`
and removes `gs://` and an optional trailing slash for the dataset bucket.
This setting supplies Terraform's `bucket_name` dataset input, overriding
any bucket name supplied in a variable file or command-line variable.
`TRAINING_OUTPUT_BUCKET_URI` from the same file supplies the output bucket;
preflight sets `artifact_prefix` to that URI plus `/runs`, overriding
older output settings in variable files or command-line variables. Both bucket
values are redacted from reports, checkpoint output, and recorded commands.
The URI must name a bucket without an object path. Terraform uses the local
`terraform/runs/training_vm/terraform.tfstate` file under the production folder.
Initialization uses `-reconfigure`; it does not migrate remote state.
Local state, `.terraform/`, and saved plans are private generated files.

```bash
uv run --frozen python terraform/preflight/preflight.py \
  --config-name detection \
  --var-file /path/to/run.tfvars
```

`--config-name` is required and has no default. It accepts only the recipes in
`conf/runs/`: `conf/runs/detection.yaml` is `detection`. Preflight passes
it to Terraform as `run_config_name`.

Individual Terraform variables may also be supplied directly:

```bash
uv run --frozen python terraform/preflight/preflight.py \
  --config-name detection \
  --var 'run_id=run-20260926-a' \
  --var 'run_parameter=fv-run-dev' \
  --var 'project_id=my-project' \
  --var 'service_account_email=trainer@my-project.iam.gserviceaccount.com' \
  --var 'artifact_prefix=gs://my-operations-bucket/runs'
```

Use `--skip-write-probe` only when a read-only cloud preflight is explicitly
required. That reduces coverage because run-artifact writeability is not proven.

## Reports and checkpoints

Every invocation writes a timestamped directory under `reports/` unless
`--report-dir` is supplied. A passing run contains:

- `preflight-report.txt` — ordered human-readable checkpoint history;
- `preflight-report.json` — structured results with commands and timings;
- `deployment.tfplan` — exact saved Terraform plan inspected by preflight;
- `deployment-plan.json` — machine-readable plan used for plan checks;
- `deployment-manifest.json` — apply handoff containing the plan SHA-256,
  digest-pinned training image, Dataset Artifact URI and manifest SHA-256, and
  other reviewed deployment facts.

Major checkpoints are:

1. `LOCAL_TOOLING`
2. `REPOSITORY_CHECKS`
3. `RECIPE_CHECKS`: composes the selected recipe and checks its image channels.
4. `STATIC_TERRAFORM`
5. `TERRAFORM_PLAN`
6. `PLAN_CHECKS`
7. `GCP_PREREQUISITES`
8. `RUN_ID_UNUSED`: fails if any run folder under `artifact_prefix` already
   uses this `run_id`, for any recipe or dataset. Choose a new `run_id`.
9. `ARTIFACT_WRITE_PROBE`
10. `DEPLOYMENT_MANIFEST`
11. `SUMMARY`

A `FAIL` is blocking. A `WARN` records reduced certainty where Google Cloud
does not expose a dependable blocking signal. It also reports images that have
several annotation files when the loader ignores the extra ones or the recipe's
own loader must choose: confirm that the recipe trains on the intended files. Do not downgrade a failed
check to a warning merely to get an apply through.

## Apply discipline

Review the exact saved plan:

```bash
terraform -chdir=terraform/runs/training_vm show \
  terraform/preflight/reports/<timestamp>/deployment.tfplan
```

Then apply through the canonical launcher:

```bash
scripts/runs/deploy_training_vm.sh \
  --manifest terraform/preflight/reports/<timestamp>/deployment-manifest.json
```

The launcher hashes `deployment.tfplan` again and refuses to apply it if the
plan differs from what preflight approved. It then reports major apply/runtime
checkpoints and verifies that the Dataset Artifact manifest hash observed by
the VM matches the hash recorded during preflight.

Do not rerun `terraform plan` between review and apply. Do not call
`terraform apply` directly for this GPU workflow unless diagnosing the launcher
itself under explicit operator control.

## Local startup regression checks

Run `bash terraform/tests/check_startup.sh` from this production folder. It uses
Terraform to render the real startup template and checks valid default/custom
paths plus broken syntax, traversal, mismatched mounts, and shell substitution.
It executes no startup commands and creates no resources.

Preflight confirms that the exact digest selected in the saved plan exists in
Artifact Registry. It uses no local Docker and runs no container.

The image build runs `docker image inspect` (Linux/amd64 and the canonical
entrypoint) before the push to Artifact Registry.

The pre-push Docker build (`tools/docker_container_tests.sh`) runs the GPU
training suite `scripts/runs/check_training_e2e.sh`.
