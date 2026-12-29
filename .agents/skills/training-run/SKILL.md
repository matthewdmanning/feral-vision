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
model_sources:            # what the model config was verified against
  - https://docs.ultralytics.com/models/yolo11/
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
fit_warnings: []          # each WARN of the fit checks, and why it is safe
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
  `log_model` replaces `/` and `:` with `--`, so `org/model` registers as
  `org--model`.
- With the default tracking URI, each VM starts an empty MLflow database. Every
  run therefore registers version 1. The `run_id` tells the runs apart.

### Check for an existing registration

1. Search `feral-vision/conf/model/` for the same `architecture.source` and
   `id`. A file whose `output_size` also matches is the model: use it. It needs
   no registry entry, because training reads only this file. When its
   `details.read_from` names no doc link or class, verify it as in
   [Verify the model config](#verify-the-model-config).
2. Otherwise, call `get_model` of the `model-inspector` MCP server with the
   name. It searches the offline registry, then `@register` classes in `src/`.
   An unknown name returns the closest names.

### Register a new model

Only when both checks find nothing:

1. Get the model's provider, meaning the library or organization that publishes
   it. When the request does not name it, or `list_adapters` does not list it,
   find it in the model's official docs or model card. Then check the provider's
   docs for tools that state the model's requirements, and use them in step 4.
   A provider without an adapter cannot be registered or trained yet: tell the
   user what you found.
2. `list_models` finds the provider's exact model ID.
3. `inspect_model` returns `config`, `cv_task`, `metadata`, and `missing`.
4. [Verify the model config](#verify-the-model-config), and correct
   `config.details`.
5. Set `config.architecture.output_size` to the Dataset's sizes, such as
   `{classes: 2}`. See [Configuration](../../../docs/agents/configuration.md)
   for the names that each source accepts.
6. `save_model` writes the first two records. Give a variant its own name, such
   as `yolo11n_binary`. Set `overwrite` only when the user asks to replace a
   model.

A class in `src/` has no provider, so steps 1 to 3 do not apply. Write its model
config by hand from `get_model` output, as in `conf/model/net.yaml`.

### Verify the model config

**Verify every new model config against its source, even when the inspector
reports nothing in `missing`.** The inspector reads installed files, which can
hold defaults or placeholders. Preflight compares the recipe with these recorded
facts, so a wrong fact makes its checks wrong too.

Verify `in_channels`, `input_size`, `min_input_size`, `size_divisor`,
`fixed_input_size`, `image_mean`, `image_std`, the task, and the class count:

| Model | Verify against | Put in `details.read_from` |
| --- | --- | --- |
| Published by a provider | The model's official docs or model card, for the installed version. The model's library and task decide where the facts are; see [Model inspector](../../../docs/guide/quickstart.rst#model-inspector). When the docs do not answer, search the web for how that library states its input size | The link of each page that states a fact |
| Defined by code, in `src/` or a Torch Hub repository | The code, read in the order below | The class's import path, or the link of the source file |

For a model defined by code, read the source and do not run downloaded code:

1. **Comments and docstrings** of the class, its layers, and `forward`: they
   state the intended input, such as `# 3 x 32 x 32`.
2. **The input layer**: the first layer that `forward` calls, which can differ
   from the first one in `__init__`. Its `in_channels` is `details.in_channels`.
3. **The layers that fix a size**: the input layer seldom does. A flatten before
   a `Linear` layer, without adaptive pooling before it, or a position embedding
   of fixed length, sets `fixed_input_size: true`. Work back through the strides and pools to
   `input_size`. In `Net`, the first layer accepts any size, but `fc1` takes
   16 x 5 x 5 values, which a 32-pixel image gives.

Rules for both:

- Record a fact only when a source states it, or the code shows it. Leave the
  others out, and tell the user which ones you could not verify.
- When the docs or comments disagree with the installed code, record what the
  code does and tell the user about the difference.
- **Never find a requirement by trying values.** A model can accept a wrong
  size without an error.

Done when: one model config matches the request's source, ID, task, and output
size; it sets `details.in_channels`; and each fact in `details` has its source
in `read_from` and `model_sources`.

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
| `data.image_size` | the size facts in `model.details`: a multiple of `size_divisor`, not below `min_input_size`, and equal to `input_size` when `fixed_input_size` is true. Use `input_size` unless the user asks for another size |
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

Then compare the recipe with its model, using the same checks as preflight. Run
it now, because an error found in step 6 needs a new image:

```bash
uv run --frozen python feral-vision/scripts/check_recipe.py <recipe>
```

- `FAIL`: correct the recipe. Change `model.details` only when its source shows
  that the recorded fact is wrong, never to make the check pass.
- `WARN`: nothing states the fact, or the difference can be deliberate. Find the
  fact in the model's source, and write why it is safe in `fit_warnings`.

[Dataset, recipe, and model fit](../../../docs/agents/data.md#dataset-recipe-and-model-fit)
explains each check.

The image contains the config, so merge the change through a PR before step 5.

Done when: every row holds, the contract tests pass, no check is `FAIL`, each
`WARN` is in `fit_warnings`, and the change is on `main`.

## 4. Find the Dataset

Route the live read to
[`google-cloud-engineer`](../../../.claude/agents/google-cloud-engineer.md).
Find the published `data/<data config>/<version>` prefix and read the
generation of its `dataset-artifact.json`. The manifest must have `files`
entries, and each path under `data.root` in the recipe must exist under
`payload/`. For the built-in loader, each image also needs an annotation file of
the type that the task reads; see
[Annotation files per image](../../../docs/agents/data.md#annotation-files-per-image).
It must also hold no BMP, TIFF, AVIF, or HEIC image: see
[Convert images](#convert-images).
The classes in `annotations/names.yaml`, when it exists, must number
`train.num_classes`, with IDs from 0 without gaps. When no published version meets these conditions, go to the
placeholder below.

Done when: the prefix and the manifest generation are known.

### Convert images

Only for the built-in loader, when `images/` holds a BMP, TIFF, AVIF, or HEIC
file. Preflight blocks these files. A published version cannot change, so the
converted Dataset is a new version.

The command converts BMP, TIFF, and AVIF. When the Dataset holds HEIC images, stop
and ask the user to convert them with a tool of their choice.

1. Convert the workspace that the version was published from, with the command in
   the [conversion README](../../../feral-vision/conf/conversion/README.md). It
   runs on a CPU. When no copy of the workspace exists, stop the chain and ask the
   user for it.
2. Show the user how many images the command reports as changed. For rotated
   images, check that their boxes and masks match.
3. Register the new `payload/` with DVC and publish it under a new version; see
   [Datasets](../../../docs/guide/dataset.rst). Then repeat step 4 of the chain.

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

A `FAIL` enters the [debug cycle](#debug-cycle). A `WARN` does not stop preflight,
so read each one in `preflight-report.txt`. Add those of the fit checks
(`model_task`, `model_classes`, `image_size`, `image_normalization`, `image_files`,
`annotation_type`, `dataset_classes`, `box_files`) to `fit_warnings`. Preflight opens no image, and
reads at most 20 label files.

Done when: `deployment-manifest.json` has `"status": "ready-for-apply"`, the
saved plan creates exactly one VM and changes nothing else, and `fit_warnings`
explains each fit `WARN`.

## 7. Launch, verify, and destroy

Tell the user the recipe, Dataset version, epochs, maximum run time, estimated
cost, and `fit_warnings`.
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
| Preflight, a fit check | the `FAIL` line in `preflight-report.txt`, and the model's source | this agent |
| Preflight, any other check | `preflight-report.txt` in the report folder | `terraform-engineer` |
| Launch or training | `failed_stage` in `training-evidence.json`, `startup.log`, `console.log` | `terraform-engineer`; this agent for the `train` stage |

A failed or timed-out launch can leave a VM that is still billed. Tell the user
at once, and offer the destroy commands after the evidence is saved. Terraform
deletes the VM after `max_run_duration_seconds`, default 24 hours. The launcher
stops waiting after `TRAINING_TIMEOUT_SECONDS`, default 4 hours.
