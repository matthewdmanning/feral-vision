# Program Flow

## Model prep

The model-inspector MCP tools gather provider information and save it to
``models/registry/model_registry.json``. ``inspect_model`` uses the selected
source adapter; ``list_models`` discovers provider model identifiers and native
construction locations; ``save_model`` preserves configuration, ``cv_task`` and
provider metadata; ``get_model`` retrieves the offline entry and Hydra YAML,
or, for an ``nn.Module`` marked ``@register("name")`` in ``src``, a ``local``
configuration read from the code without importing it.
Prep does not use MLflow. Training registers trained models (below); sourced
models are not registered in MLflow. Available pretrained weights are gathered
facts, while starting-weight selection is a setup choice. The prep handoff is
a Hydra ``DictConfig``. See [Model inspector](../guide/quickstart.rst#model-inspector)
for provider-specific inputs and download permissions.

The prep tool surface is limited to provider listing, model search/filtering,
metadata inspection, offline save and retrieval. Search and exact-match filters
are arguments to ``list_models``. ``save_model`` writes the registry entry and
the Hydra model config ``feral-vision/conf/model/<name>.yaml``. Prep does not
edit source files, load weights, download repository archives or run
downloaded code. Architecture ``details`` of a provider's model come from its docs
and published metadata, without building the model. Only a class in this
repository is built, on the meta device (no weight data), to read its layers.

## Training and inference

For the distinction between reusable training behavior and concrete
Hydra/Terraform choices, read [Training architecture](training.md). The
training loop belongs in the library; this deployment flow does not make it
production-specific.

The library uses one loss-computation callable and one optimizer loop. Run-level
MLflow metadata, asynchronous epoch metric submission/completion, and selected
model publication are separated into `training/tracking.py`. Detection batching
and native-assigned loss computation are independent functions. See
[Training architecture](training.md#training-execution-contracts) for the
current call contracts; these changes do not alter deployment or Dataset
publication ownership.

Hydra selects common task execution and prepared DataLoaders. Built-in loss
functions preserve tensor/semantic outputs and native TorchVision, Hugging
Face, and Ultralytics training contracts. MLflow publication serializes the
selected native model without a project inference pass or tensor-only output
conversion, and registers it under `model.architecture.id` (`/` and `:` become
`--`); its format and optional examples/signatures are Hydra settings.

Inference consumes the published model through an MLflow URI (including
registered versions and aliases), loads it once with `build_predictor`, and
runs prepared batches through native PyTorch inference. Hydra selects device,
calling convention, forward options, and optional processors. Outputs keep
their provider's structure. See [Inference](inference.md) for the contract.

Training and inference share Hydra DataLoader construction in `data.loading`.
Native library datasets and custom human-annotation/distillation (future) sources can
retain their own target structures. `Predictor.predict_dataset` explicitly
separates model inputs from labels and yields predictions with original targets
for accuracy scoring; input-only streams retain `predict_batches` semantics.
Dataset/collator and loss/metric choices define annotation interpretation.

## Generic container training

Start with the prepared VM/container and already-created cloud inputs. Download
those inputs, then invoke `scripts/runs/cloud_train.sh` with the selected Hydra
config. It calls the library builders and `Trainer.fit`, captures logs, saves
history and exports run outputs to an instance/attempt prefix in the existing
bucket. It runs no DVC operations and forwards its arguments as Hydra overrides. Terminal status is
published after final output verification, including when training fails.

See the [training guide](../guide/training.rst) for inputs, output locations and
recovery. The training VM deployment below runs this runner through
`container_train.sh`.

## GPU training deployment

```mermaid
flowchart TB
    upstream["Upstream dataset publication / versioning"]
    dataset["Published Dataset Artifact\npayload + dataset-artifact.json"]
    recipe["feral-vision/conf/runs/&lt;recipe&gt;.yaml"]
    dockerfile["feral-vision/deploy/Dockerfile.gcp\nNVIDIA CUDA 13 base"]
    cloudbuild["feral-vision/deploy/cloudbuild.training-image.yaml"]
    registry["Artifact Registry\ndigest-pinned training image"]
    preflight["feral-vision/terraform/preflight/preflight.py"]
    plan["Reviewed saved Terraform plan\n+ deployment-manifest.json"]
    terraform["feral-vision/terraform/runs/training_vm/"]
    vm["Single T4 VM + NVMe Local SSD\nNVIDIA driver 580"]
    auth["Docker runtime + Artifact Registry auth"]
    staged["Staged Dataset Artifact\nmanifest SHA verified"]
    train["feral-vision/scripts/runs/container_train.sh\nCUDA visibility verified"]
    mlflow["MLflow run + Dataset Artifact lineage"]
    evidence["training-evidence.json\n+ exact dataset-artifact.json"]

    upstream --> dataset
    dockerfile --> cloudbuild --> registry
    recipe --> cloudbuild
    dataset --> preflight
    registry --> preflight
    terraform --> preflight --> plan
    plan --> terraform --> vm --> auth
    dataset --> vm --> staged --> train
    registry --> auth --> train
    recipe --> train
    train --> mlflow
    train --> evidence
    staged --> mlflow
    staged --> evidence
```

Scripts acquire or modify a Dataset only when the requested input is absent.
DVC registers each selected prepared Dataset independently through
`feral-vision/scripts/data/register.sh`: `dvc add` creates its sibling metadata file and a
targeted `dvc push` stores its contents. There is no fixed DVC preparation DAG
or broad ownership of raw/processed/augmented parent directories.

The cloud publisher still uploads the payload and manifest directly; connecting
that input to its durably preserved DVC version remains open work. See the
[Dataset guide](../guide/dataset.rst) for commands, inputs, outputs, and remaining
gaps. The GPU VM consumes the already-published Dataset Artifact and does not
run DVC or generate a replacement lockfile. `dataset-artifact.json` is the
provenance record across that seam.

The training image has one build path: `feral-vision/deploy/Dockerfile.gcp` through
`feral-vision/deploy/cloudbuild.training-image.yaml`. The digest-pinned NVIDIA CUDA 13 base
matches the CUDA major used by the locked PyTorch runtime; PyTorch supplies its
own locked CUDA/cuDNN user-space dependencies. There is no intermediate Feral
Vision base image and no run-specific training image.

Terraform owns the disposable VM lifecycle. Preflight validates the exact
saved plan and records its SHA-256 together with the training-image digest and
Dataset Artifact manifest SHA-256. `feral-vision/scripts/runs/deploy_training_vm.sh` applies only that
reviewed plan and waits for terminal training evidence.

After VM creation, startup proves host Docker/NVIDIA tooling, configures Docker
for Artifact Registry using the VM identity, pulls the exact digest, verifies
the Dataset Artifact, and confirms CUDA from inside the real training image.
VM creation or RUNNING status is not training success.

[Cloud Operations](cloudops.md) · [Terraform roots](../../.claude/agents/terraform-engineer/roots.md) ·
[Configuration](configuration.md) · [Training guide](../guide/training.rst)
