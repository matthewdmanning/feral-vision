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
blocked_by: null          # failed step and first error
root_cause: null          # cause and its evidence
fix: null                 # change made and how it was verified
```

A blocked record needs `root_cause` and `fix` before another attempt. To resume
a chain that did not fail, start at the first step whose fields are `null`.
Steps 1 to 4 are safe to repeat. Steps 5 to 7 change cloud state: read that state before you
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

1. Get the model's provider, meaning the library or organization that publishes
   it. When the request does not name it, or `list_adapters` does not list it,
   find it in the model's official docs or model card. Then check the provider's
   docs for tools that state the model's requirements, and use them in step 4. A provider without an adapter cannot be registered or trained yet:
   tell the user what you found.
2. `list_models` finds the provider's exact model ID.
3. `inspect_model` returns `config`, `cv_task`, `metadata`, and `missing`.
4. Complete the input requirements in `config.details`. The model's type, meaning
   its library and task, decides which method states them; see
   [Model inspector](../../../docs/guide/quickstart.rst#model-inspector).
   - `missing` names every requirement that is still unknown. The record is then
     incomplete, not failed: keep the facts that were found. For example, a size
     of 640 without YOLO's `size_divisor` of 32 is incomplete.
   - For each unknown requirement, or when the inspector does not match the
     library's own methods for this model, read the model's official docs before
     anything else. If they do not answer it, search the web for how to find the
     accepted input size of that model or library. Put the source's link in
     `details.read_from`.
   - **Never find a requirement by trying values.** A model can accept a wrong
     size without an error.
   - When no source states it, leave it out, continue, and tell the
     user which one is unknown. Only `in_channels` is required to train.
5. Set `config.architecture.output_size` to the Dataset's sizes, such as
   `{classes: 2}`. See [Configuration](../../../docs/agents/configuration.md)
   for the names that each source accepts.
6. `save_model` writes the first two records. Give a variant its own name, such
   as `yolo11n_binary`. Set `overwrite` only when the user asks to replace a
   model.

Done when: one model config matches the request's source, ID, task, and output
size, and sets `details.in_channels`.

## 3. Write the Hydra config

Read [Configuration](../../../docs/agents/configuration.md) and the
[task table](../../../docs/agents/training.md#hydra-selects-common-task-execution).
Add only the component files that differ, then one complete recipe in
`feral-vision/conf/runs/`. Check each row against the files:

| Setting | Must match |
| --- | --- |
| `train.task` | the model's `cv_task` and the Dataset's annotations |
| `train.num_classes` | the model's `output_size.classes` and the Dataset's class count |
| `model.details.in_channels` | the channels of the images that the loader delivers: 1 for gray, 3 for RGB. The fallback reader converts images to it. See [Image channels](../../../docs/agents/data.md#image-channels) |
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

A `FAIL` enters the [debug cycle](#debug-cycle).

Done when: `deployment-manifest.json` has `"status": "ready-for-apply"` and the
saved plan creates exactly one VM and changes nothing else.

## 7. Launch, verify, and destroy

Tell the user the recipe, Dataset version, epochs, maximum run time, and
estimated cost.
**Gate.** The operator then runs, from `feral-vision/`:

```bash
scripts/runs/deploy_training_vm.sh --manifest terraform/preflight/reports/<timestamp>/deployment-manifest.json
```

A `RUNNING` VM is not a successful run. A failure enters the
[debug cycle](#debug-cycle). After the outputs are verified, hand
over the `terraform-engineer` destroy commands. **Gate.**

Done when: the launcher exits 0, `training-evidence.json` reports success with
the manifest's Dataset SHA-256, and the VM is destroyed or the user keeps it.

## Failures

Every failure, in any step, enters the debug cycle. Another attempt is allowed
only after the **root cause** is found and fixed. An unclear failure is never
restarted, not even once to see whether it passes.

### Debug cycle

1. **Stop.** Set `status: blocked` in the record. Keep the VM, logs, and
   reports as they are.
2. **Collect evidence.** Read the first error, not the last one, from the
   source in the table below.
3. **Find the root cause.** Name the file, setting, or cloud state that caused
   the error, and show the evidence that links them. "Flaky", "transient", and
   "timed out" describe a symptom. A provider outage counts only when the
   provider's response or status page shows it.
4. **Fix the cause** in the step that owns it. Keep every check at its severity.
5. **Verify the fix** without a new attempt: show that the condition from item
   3 is gone, by reading the config, code, or cloud state, or by a unit test.
6. **Try again** from the step that owns the fix, with its approval gates. A
   new launch needs a new `run_id`, and a config or library change needs a new
   image.

When the evidence does not settle the cause, stay blocked. Report what is
known, what was ruled out, and the evidence that is missing.

| Failure | Evidence | Who finds the cause |
| --- | --- | --- |
| Model inspection or download | the provider error | this agent |
| Contract tests | the first failed assertion | this agent |
| Cloud read or write, such as a 403 | the API error | `google-cloud-engineer` |
| Image build | the Cloud Build log | `google-cloud-engineer` |
| Preflight | `preflight-report.txt` in the report folder | `terraform-engineer` |
| Launch or training | `failed_stage` in `training-evidence.json`, `startup.log`, `console.log` | `terraform-engineer`; this agent for the `train` stage |

A failed or timed-out launch can leave a VM that is still billed. Tell the user
at once, and offer the destroy commands after the evidence is saved. Terraform
deletes the VM after `max_run_duration_seconds`, default 24 hours. The launcher
stops waiting after `TRAINING_TIMEOUT_SECONDS`, default 4 hours.
