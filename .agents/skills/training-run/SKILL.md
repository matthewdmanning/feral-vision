---
name: training-run
description: Take a training request from Hydra config to a launched GPU run. Use when the user asks to set up, configure, or start a training run, or to train a named model on a named Dataset.
argument-hint: "[model, dataset, and task to train]"
---

# Training run

A chain of seven steps. Each step hands its **output** to the next. A step
starts only when the previous step's "Done when" holds.

Hydra configuration expresses every training request. The scripts, image build,
and Terraform root already exist: write configuration files only. The first
training execution is the GPU run, so the checks in step 3 must all hold.

Run commands from the repository root. Keep project IDs, bucket names, service
account emails, and digests out of files, commits, and PRs.

| Step | Output | Used by |
| --- | --- | --- |
| 1. Request | model, Dataset, task, class count, changed settings | 2, 3, 4 |
| 2. Model | `feral-vision/conf/model/<model>.yaml` | 3 |
| 3. Hydra config | `<recipe>`: file name in `feral-vision/conf/runs/`, without `.yaml` | 4–7 |
| 4. Dataset | `dataset_artifact_prefix`, `dataset_manifest_generation` | 5 |
| 5. Image and run settings | `training_image`, `run_id` | 6 |
| 6. Preflight | `deployment-manifest.json` | 7 |
| 7. Launch | `training-evidence.json` | the user |

## Handoff record

After each step, print the record with every field known so far. A later step
reads its inputs from the record, never from memory. Write `null` for a field
that is not known yet. This example is the record after step 3:

```yaml
step: 3
status: done              # done | blocked
request: Train tiger identification on ATRW
model_config: yolo11n_cls # file name in conf/model/, without .yaml
data_config: atrw_reid    # file name in conf/data/, without .yaml
task: classification      # a train.task value
num_classes: 107
changed_settings: {}      # Hydra key: value
recipe: atrw_reid         # file name in conf/runs/, without .yaml
config_commit: 7d48867    # commit on main that holds the recipe
dataset_artifact_prefix: null      # data/<data config>/<version>
dataset_manifest_generation: null  # quoted digits
training_image: null      # verified | null; the digest stays in Parameter Manager
run_id: null              # 3-40 characters: a-z, 0-9, hyphen
max_run_duration_seconds: null
estimated_cost_usd: null
preflight_report: null    # terraform/preflight/reports/<timestamp>
approvals: []             # gate and time of each approval
blocked_by: null          # failed check and what clears it
```

To resume, start at the first step whose fields are `null`. Steps 1 to 4 are
safe to repeat. Steps 5 to 7 change cloud state: read that state before you
repeat one.

When you route work to an agent, send only the record fields that it needs, the
exact question, and the fields that it must return.

## Approval gates

Stop and get the user's approval, separately, before each one:

- an image build (billed)
- a new Parameter Manager version
- the launch (billed GPU VM)
- the destroy

Approval of one gate, or of the chain as a whole, does not cover the next gate.

The operator runs preflight, launch, and destroy on their own machine. Hand
over the exact command. See
[`terraform-engineer`](../../../.claude/agents/terraform-engineer.md).

## 1. Read the request

Map the request to a model, a Dataset, a task, and the settings to change.
Search `feral-vision/conf/` first: an existing recipe can already match. Read
[`ACTION_ITEMS.md`](../../../ACTION_ITEMS.md) and the newest file in
`.maestro/sessions/` for open blockers, and check each one against the current
code. A blocker on the chosen recipe stops the chain. Ask only for a model,
Dataset, or task that neither the request nor the config settles.

When `feral-vision/conf/data/` has no config for the Dataset, go to
[Placeholder: Dataset preparation](#placeholder-dataset-preparation) now.

Done when: each value is known, and an existing recipe is chosen or ruled out.

## 2. Find or register the model

### How registration works

| Record | Written by | Read by |
| --- | --- | --- |
| Hydra model config, `feral-vision/conf/model/<name>.yaml` | `save_model`, or by hand | training |
| Offline registry entry, `models/registry/model_registry.json` | `save_model` | `get_model` |
| MLflow Registered Model and Model Version | training, after the last epoch | the user, from `mlflow-export/` in the run outputs |

- The first two describe a model before training. They hold no weights.
- MLflow names the Registered Model after `architecture.id`, not after the
  config. `yolo11n` and `yolo11n_binary` both register as `yolo11n.pt`.
- With the default tracking URI, each VM starts an empty MLflow database. Every
  run therefore registers version 1. The `run_id` tells the runs apart.

### Check for an existing registration

1. Search `feral-vision/conf/model/` for the same `architecture.source` and
   `id`. A file whose `output_size` also matches is the model: use it. It needs
   no registry entry, because training reads only this file.
2. Otherwise, call `get_model` of the `model-inspector` MCP server with the
   name. It searches the offline registry, then `@register` classes in `src/`.
   An unknown name returns the closest names.

### Register a new model

Only when both checks find nothing:

1. `list_models` finds the provider's exact model ID.
2. `inspect_model` returns `config`, `cv_task`, and `metadata`.
3. Set `config.architecture.output_size` to the Dataset's sizes, such as
   `{classes: 2}`. See [Configuration](../../../docs/agents/configuration.md)
   for the names that each source accepts.
4. `save_model` writes the first two records. Give a variant its own name, such
   as `yolo11n_binary`. Set `overwrite` only when the user asks to replace a
   model.

Done when: one model config matches the request's source, ID, task, and output
size.

## 3. Write the Hydra config

Read [Configuration](../../../docs/agents/configuration.md) and the
[task table](../../../docs/agents/training.md#hydra-selects-common-task-execution).
Add only the component files that differ, then one complete recipe in
`feral-vision/conf/runs/`. Check each row against the files:

| Setting | Must match |
| --- | --- |
| `train.task` | the model's `cv_task` and the Dataset's annotations |
| `train.num_classes` | the model's `output_size.classes` and the Dataset's class count |
| `data.class_similarity` | empty, or one value for each class |
| `train.dataloader` | a reader for the Dataset's annotation format. Null selects the fallback reader, which needs one label file per image and cannot read COCO JSON |
| batch from `train.dataloader` and its collator | the batch contract in the task table for this provider and task |
| paths in `train.dataloader` | start with `${data.root}`, which the VM overrides |
| `train.device` | `cuda` |
| scheduler length, such as `T_max` | `train.epochs` |

Then confirm that the recipe composes. This reads configuration only:

```bash
uv run --frozen pytest -q tests/test_config_contracts.py
```

The image contains the config, so merge the change through a PR before step 5.

Done when: every row holds, the contract tests pass, and the change is on `main`.

## 4. Find the Dataset

Route the live read to
[`google-cloud-engineer`](../../../.claude/agents/google-cloud-engineer.md).
Find the published `data/<data config>/<version>` prefix and read the
generation of its `dataset-artifact.json`. The manifest must have `files`
entries, and each path under `data.root` in the recipe must exist under
`payload/`. When no published version meets these conditions, go to the
placeholder below.

Done when: the prefix and the manifest generation are known.

### Placeholder: Dataset preparation

**Not written yet.** Dataset preparation is a separate Data workflow with its
own Terraform root. The `training_vm` root never prepares data.

Stop the chain. Tell the user which Dataset is missing and that this workflow
does not exist yet. It must hand back a data config, a published Dataset Artifact, and the
generation of its manifest. The chain then resumes at step 1.

## 5. Prepare the image and run settings

Route live reads and writes to `google-cloud-engineer`. Read
[the training VM README](../../../feral-vision/terraform/runs/training_vm/README.md)
for the commands.

1. **Image**: compare `config_commit` with the image. Run the
   [image check](../../../docs/agents/cloudops.md#check-for-an-existing-image-first).
   Reuse a digest only when its commit has the same `src/`, `feral-vision/`,
   and `uv.lock` as `main`. If the tag does not name a commit, ask the operator
   which commit it holds. Otherwise, build with
   `feral-vision/scripts/cloud/build_training_image.sh`. **Gate.**
2. **Run settings**: choose an unused `run_id` and add a Parameter Manager
   version with that name. **Gate.**
3. **Cost limit**: set `max_run_duration_seconds` in `run.tfvars` to the
   shortest time that fits the epochs. Look up the current price of the
   [VM shape](../../../feral-vision/terraform/runs/training_vm/README.md#fixed-deployment-shape)
   and multiply it by that time. Google Cloud spend must stay under $5 a month.
   If the estimate or its price is unknown, or it exceeds the limit, tell the
   user before step 6.

Done when: the version named `run_id` holds a digest-pinned image, the Dataset
prefix, and the quoted manifest generation.

## 6. Provision with Terraform and run preflight

The `training_vm` root already provisions one T4 VM. Its inputs go in
`run.tfvars` (Git-ignored). Send a request for a different VM shape or a new
resource to `terraform-engineer`.

The operator runs, from `feral-vision/`:

```bash
uv run --frozen python terraform/preflight/preflight.py --config-name <recipe> --var-file terraform/runs/training_vm/run.tfvars
```

Send a `FAIL` report to `terraform-engineer`. Fix the cause and run preflight
again; keep every check at its severity.

Done when: `deployment-manifest.json` has `"status": "ready-for-apply"` and the
saved plan creates exactly one VM and changes nothing else.

## 7. Launch, verify, and destroy

Tell the user the recipe, Dataset version, epochs, maximum run time, and
estimated cost.
**Gate.** The operator then runs, from `feral-vision/`:

```bash
scripts/runs/deploy_training_vm.sh --manifest terraform/preflight/reports/<timestamp>/deployment-manifest.json
```

A `RUNNING` VM is not a successful run. After the outputs are verified, hand
over the `terraform-engineer` destroy commands. **Gate.**

Done when: the launcher exits 0, `training-evidence.json` reports success with
the manifest's Dataset SHA-256, and the VM is destroyed or the user keeps it.

## Failures and limits

| Failure | Action | Limit |
| --- | --- | --- |
| Model inspection or download fails | Retry, then report the provider error | 2 retries |
| Contract tests fail | Fix the config that the error names; each attempt changes something | 3 attempts |
| Cloud read returns 403 | Report the missing access; never guess the value | no retry |
| Image build fails | Fix the first error in the log; a new build is a new gate | no automatic retry |
| Preflight fails | `terraform-engineer` finds the cause | no automatic retry |
| Launch fails or times out | Keep the VM, read `failed_stage` and `startup.log`; use a new `run_id` for the next attempt | `TRAINING_TIMEOUT_SECONDS`, default 4 hours |

When the launcher times out, the VM can still be running and billed. Terraform
deletes it after `max_run_duration_seconds`, default 24 hours.

When the chain stops, print the record with `status: blocked` and fill in
`blocked_by`.
