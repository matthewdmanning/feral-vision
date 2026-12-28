---
name: training-run
description: Take a training request from Hydra config to a launched GPU run. Use when the user asks to set up, configure, or start a training run, or to train a named model on a named Dataset.
argument-hint: "[model, dataset, and task to train]"
---

# Training run

A chain of eight steps. Each step hands its **output** to the next. A step
starts only when the previous step's "Done when" holds.

Run commands from the repository root. Keep project IDs, bucket names, service
account emails, and digests out of files, commits, and PRs.

| Step | Output | Used by |
| --- | --- | --- |
| 1. Request | model, Dataset, task, class count, changed settings | 2, 3 |
| 2. Model | `feral-vision/conf/model/<model>.yaml` | 3 |
| 3. Hydra config | `<recipe>`: file name in `feral-vision/conf/runs/`, without `.yaml` | 4–8 |
| 4. Script, only if needed | a Hydra `_target_` | 3, 5 |
| 5. Dry run | exit 0 on sample data, merged PR | 6 |
| 6. Cloud inputs | `training_image`, `dataset_artifact_prefix`, `dataset_manifest_generation`, `run_id` | 7 |
| 7. Preflight | `deployment-manifest.json` | 8 |
| 8. Launch | `training-evidence.json` | the user |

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
the newest file in `.maestro/sessions/` for blockers that earlier runs left
open, and check each one against the current code. Ask
only for a model, Dataset, or task that neither the request nor the config
settles.

Done when: each value is known, and an existing recipe is chosen or ruled out.

## 2. Register the model

Reuse a config in `feral-vision/conf/model/` when it matches. Otherwise use the
`model-inspector` MCP tools in order: `list_models`, `inspect_model`,
`save_model`. `save_model` writes the offline registry entry and the Hydra
model config. Set `architecture.output_size` to the Dataset's sizes.

This is registration before training. Training itself registers the trained
model in the MLflow Model Registry, and the run exports that record to
`mlflow-export/`.

Done when: the model config exists and its task matches the request.

## 3. Write the Hydra config

Read [Configuration](../../../docs/agents/configuration.md). Add only the
component files that differ, then one complete recipe in
`feral-vision/conf/runs/`. Select a `train.dataloader` that reads the Dataset's
annotation format. With none, the fallback reader needs one label file per
image and cannot read COCO JSON.

```bash
uv run --frozen pytest -q tests/test_config_contracts.py
```

Done when: the contract tests pass and `train.num_classes`, the model's output
size, and the Dataset's class count agree.

## 4. Write a script, only if needed

Go to step 5 when Hydra can select an existing dataset, transform, loss, or
collator from the library, TorchVision, or PyTorch. Otherwise, write the
smallest missing piece:

- Reusable training behavior goes in `src/sightkit_learn/`, with a test.
- Dataset conversion goes in `feral-vision/scripts/data/`. It belongs to the
  Data workflow and runs on a CPU.

The launch, image build, and Terraform root already have scripts. Use them.

Done when: the recipe names the new code as a `_target_` and its test passes.

## 5. Dry run

This gate catches loader, loss, and class errors before a GPU is billed. It
calls the same `train` function as the VM.

Make `SAMPLE` a folder with the published payload's layout (`images/`,
`annotations/`) and a few images. Use real samples; synthetic ones prove the
format only.

```bash
ROOT="$PWD" RECIPE=<recipe> SAMPLE=<absolute sample folder> OUT="$(mktemp -d)"
(cd "$OUT" && PYTHONPATH="$ROOT/feral-vision/scripts/runs" uv run --project "$ROOT" --frozen python -c 'import sys; from run_outputs import train; train(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])' "$ROOT/feral-vision/conf" "runs/$RECIPE" "$OUT" "data.root=$SAMPLE" "tracking.tracking_uri=sqlite:///$OUT/mlflow.db" train.device=cpu train.epochs=1 train.batch_size=2)
```

On failure, fix the config (step 3) or the code (step 4), then run it again. After
three failed attempts, stop and report the last error.

The image contains the config and the library, so merge the change through a PR
before step 6.

Done when: the command exits 0, `history.json` has a finite `train_loss`, and
the change is on `main`.

## 6. Prepare the cloud inputs

Route live reads and writes to
[`google-cloud-engineer`](../../../.claude/agents/google-cloud-engineer.md).
Read [the training VM README](../../../feral-vision/terraform/runs/training_vm/README.md)
for the commands.

1. **Dataset**: find the published `data/<data config>/<version>` prefix and
   read the generation of its `dataset-artifact.json`. Each path under
   `data.root` in the dry run's `resolved-config.yaml` must exist under
   `payload/`. If the Dataset is absent, or its manifest has no `files`
   entries, stop: publishing a new version is a separate Data workflow task.
2. **Image**: run the
   [image check](../../../docs/agents/cloudops.md#check-for-an-existing-image-first).
   Reuse a digest only when its commit has the same `src/`, `feral-vision/`,
   and `uv.lock` as `main`. If the tag does not name a commit, ask the operator
   which commit it holds. Otherwise, build with
   `feral-vision/scripts/cloud/build_training_image.sh`. **Gate.**
3. **Run settings**: choose an unused `run_id` and add a Parameter Manager
   version with that name. **Gate.**

Done when: the version named `run_id` holds a digest-pinned image, the Dataset
prefix, and the quoted manifest generation.

## 7. Provision with Terraform and run preflight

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

## 8. Launch, verify, and destroy

Tell the user the recipe, Dataset version, epochs, and maximum run time.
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
| Dry run fails | Return to step 3 or 4 | 3 attempts |
| Cloud read returns 403 | Report the missing access; never guess the value | no retry |
| Image build fails | Fix the first error in the log; a new build is a new gate | no automatic retry |
| Preflight fails | `terraform-engineer` finds the cause | no automatic retry |
| Launch fails or times out | Keep the VM, read `failed_stage` and `startup.log`; use a new `run_id` for the next attempt | `TRAINING_TIMEOUT_SECONDS`, default 4 hours |

When the launcher times out, the VM can still be running and billed. Terraform
deletes it after `max_run_duration_seconds`, default 24 hours.

When the chain stops, report the last finished step, its output, and what the
next step needs.
