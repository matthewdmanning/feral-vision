# Feral Vision

Feral Vision trains and evaluates computer-vision models from reproducible
Datasets and Run Recipes. Its language separates data identity, run
configuration, experiment evidence, model lifecycle, and cloud delivery so that
each trained result can be traced without conflating the systems that store
those concerns.

Terms may be described with other language. When an agent assumes two terms are
interchangeable, it must state that assumption. A high-confidence mapping does
not block a non-critical change; a low-confidence terminology change requires
user confirmation.

## Data lineage

### Dataset Artifact

#### General

A DVC metadata record identifying a Dataset folder version: a `.dvc` file for
an added Dataset or a `dvc.lock` record for a pipeline output, together with
structured provenance including source Datasets and applicable operations,
parameters, image order, and random seeds. It is Data Lineage. `dvc add` records
contents; the workflow must retain the associated provenance.

#### Feral Vision backend

The published Cloud Storage prefix `data/<data config>/<version>/` (earlier
Artifacts: `datasets/<source>/<split>/<artifact>/`). It
holds `payload/` and `dataset-artifact.json`, the provenance manifest that GPU
training consumes and hashes. Each prepared Dataset is registered independently through `dvc add` and
`dvc push`. The cloud publisher still needs to link its published input to that
DVC version; GPU training does not use DVC metadata.

_Avoid_: Dataset, Artifact

### Dataset

A collection of images, with or without annotations. Its adjective specifies
its contents and provenance.

_Avoid_: Dataset Artifact, data path

### Original data source

The persistent, unmodified data that every Dataset Variant starts from.

_Avoid_: raw data store, Dataset Variant

### Modification

A change to data set in the Hydra config, such as conversion or augmentation.
Every modification records its parameters and seeds.

_Avoid_: stage, hand edit

### Data Source Adapter

The boundary that turns a request for a data source into a Dataset, applying
any required transformation or format conversion.

_Avoid_: Model Source Adapter, Dataset Variant

### Dataset Variant

An original data source plus any modifications, with all their parameters and
seeds. A Dataset Variant is itself a Dataset. MLflow records it as a dataset
input of the run, with a `digest` and a `source`.

_Avoid_: Configuration Variant, data ID

### Publish

#### General

Make a Dataset or Dataset Variant available through the DVC Registry.

#### Feral Vision backend

The implemented cloud publisher uploads a retained `payload/` and
`dataset-artifact.json` to a reviewed Dataset Artifact prefix. It does not
call the separate Dataset registration script or link its manifest to a DVC
version yet; connecting those steps is outstanding upstream work. Standalone
Dataset registration uses `.dvc` metadata and does not require `dvc.lock`. See the
[Dataset guide](../guide/dataset.rst).

_Avoid_: Assuming that acquisition and publishing are interchangeable

### DVC Registry

#### General

A structured DVC repository that exposes versioned Datasets through DVC
metadata. It is distinct from a DVC remote, which stores DVC-managed data.

#### Feral Vision backend

The dataset-only bucket holds the Dataset Artifact catalog; its `/dvc` prefix
is the intended DVC remote. These storage locations alone do not establish a
versioned DVC Registry. A DVC-recorded Dataset version and its connection to the
published training input remain required for the integrated cloud publication
workflow. Registration is per Dataset; no fixed preparation pipeline owns
entire raw/processed/augmented directories.

_Avoid_: DVC remote, general operational storage

### Bounding-box Detection

A computer-vision task in which each annotated object is represented by a
class-labelled rectangular bounding box. The selected model architecture and
training data annotations must both support this task.

_Avoid_: Instance segmentation, image classification

### Annotation-aware Augmentation

The derivation of a Dataset Variant that applies each geometric image transform
to its corresponding annotations, preserving their alignment with the output
image.

_Avoid_: Image-only augmentation, unchanged bounding boxes

### Data Lineage

The structured provenance connection recorded by a Dataset Artifact between a
Dataset, its source Datasets, and any applicable operations.

_Avoid_: Data path, Run Recipe

## Run configuration

### Configuration Variant

A single named configuration file containing the key-value choices for one
configuration concern.

_Avoid_: Run Recipe, configuration group

### Run Recipe

#### General

One YAML configuration file that names the model and Dataset selected for
training, including the complete, non-redundant Configuration Variants required
to run. A workflow script consumes the file; the file does not perform the
workflow.

#### Feral Vision backend

Complete named recipes live under `feral-vision/conf/runs/`. Input acquisition is a Cloud
Job concern, not a Run Recipe responsibility.

_Avoid_: Configuration Variant, executing workflow, source defaults

### Training Script

#### General

A script that trains the selected model on the selected Dataset.

#### Feral Vision backend

An image entrypoint calls the training script after supplying the Run Recipe
configuration and staged Dataset.

_Avoid_: Hydra trainer, Run Recipe, Cloud Job

### Task Adapter

A training-layer boundary that translates a task's Dataset annotations and model
outputs into batches, target assignment, and loss values while leaving the
generic training loop responsible for optimization, tracking, and checkpoints.

_Avoid_: Model Source Adapter, augmentation pipeline

### Native Target Assignment

The prediction-to-ground-truth matching policy supplied by a downloaded
detector. A Task Adapter preserves this policy when applying a project-selected
loss, unless a Run Recipe explicitly selects a different matching contract.

_Avoid_: Loss function, Annotation-aware Augmentation

### Fine-tuning Baseline

The first run for a scope that starts from downloaded pretrained weights, uses a
selected Dataset Variant, and establishes the reference run for later
comparison.

_Avoid_: From-scratch baseline, downloaded model

## Cloud deployment

### Cloud Job

#### General

A task-neutral cloud execution containing one or more Cloud Operations.

#### Feral Vision backend

A Bash or Python workflow script directs a Cloud Job. A training Cloud Job may
consume a Run Recipe; data augmentation, model training, and data downloading
are separate Cloud Operations within a Cloud Job.

_Avoid_: Cloud Run, Cloud Workflow

### Cloud Operation

An operation performed during a Cloud Job. Examples include data augmentation,
model training, and data downloading.

_Avoid_: Cloud Job, Cloud Resource

### Cloud Workflow

#### General

A forked, directed acyclic workflow that uses orchestration to coordinate Cloud
Jobs and service providers.

#### Feral Vision backend

A Bash or Python workflow script initiates the workflow. Training selection is
provided by a Run Recipe, while other Cloud Jobs may use their own operational
configuration.

_Avoid_: Linear sequence, Cloud Job, Run Recipe

### Orchestration

The coordination of Cloud Operations and Cloud Resources within a Cloud
Workflow.

_Avoid_: Cloud Service Provider, Cloud Workflow

### Cloud Service Provider

#### General

An external provider from which Cloud Resources are obtained.

#### Feral Vision backend

The current Cloud Service Provider is Google Cloud.

_Avoid_: Terraform, Cloud Resource

### Cloud Resource

#### General

A provisioned cloud asset and its lifecycle configuration, including storage,
container registry, compute, network, identity, and access policy.

#### Feral Vision backend

Terraform owns the configuration and lifecycle of every Cloud Resource. Hydra
does not mirror, override, or invoke this configuration.

_Avoid_: Cloud Job, Dataset Artifact, Run Recipe

### Terraform State

#### General

The record Terraform uses to manage Cloud Resources.

#### Feral Vision backend

The training VM root keeps state locally in
`feral-vision/terraform/runs/training_vm/terraform.tfstate`.

_Avoid_: run metadata, Data Lineage link

### Training Image Digest

#### General

An immutable content-addressed identifier for a training container image.

#### Feral Vision backend

Cloud Build publishes the training image to Artifact Registry. A
successful training-image digest is required before an image-dependent Cloud
Job can start.

_Avoid_: Mutable image tag, Dataset Artifact

## Experiment tracking

Terms in this section follow MLflow.

### Experiment

A named group of runs that share a research question. You compare their runs to
answer it.

_Avoid_: run, model

### Run

One training of one model, from start to finish. It uses one resolved Hydra
config, one Dataset Variant and fixed seeds. Earlier project documents used
"experiment" for this.

_Avoid_: experiment, Run Record

### Run metadata

Info fields that describe a run, stored in MLflow's `runs`, `params`, `tags`,
`datasets` and `inputs` tables. It holds the resolved Hydra config as `params`,
the Dataset Variant, commits, the fingerprint and hardware info. It excludes
metrics, weights and logs.

_Avoid_: Run Record, canonical config, database output

### Metrics

Results of a run, such as losses and scores, stored in MLflow's `metrics` table.
Each value has a `step`; the step is the epoch.

_Avoid_: run metadata

### Database entry

A record in the tracking database. The database stores entries; it does not
produce output.

_Avoid_: database output

### Artifact

MLflow's term: an output file of a run, such as model weights or images.
Artifacts live in the artifact store, not in the tracking database.

_Avoid_: Model Artifact, run metadata, Dataset Artifact

### Checkpoint

Model weights emitted by the training framework at a specific epoch during a
Training Script execution, usually as a `.pt` file. It does not explicitly
contain the model architecture or configuration.

_Avoid_: Artifact, model configuration

### Experiment Tracking

The practice of recording and comparing runs.

_Avoid_: Model Lifecycle Management, model tracking

## Model identity and lifecycle

### MLflow Model Registry

The database containing Registered Models.

_Avoid_: Experiment tracker, run metadata

### Registered Model

An architecture, without weights, in the MLflow Model Registry. It groups its
Model Versions. Training names it after `model.architecture.id`, with `/` and
`:` replaced by `--`.

_Avoid_: Artifact, run

### Model Version

The weights at one step of one run, under a Registered Model. Weights change
during a run, so the step matters. Seeded training can rebuild them, so storing
them is optional.

_Avoid_: Checkpoint, run, Registered Model

### Model Family

A group of models containing the same types of operations with varying
construction hyperparameters.

_Avoid_: Model Zoo, Registered Model

### Model Zoo

An online collection of many different models, some with pre-trained weights.

_Avoid_: Model Family, MLflow Model Registry

### Model Source Adapter

The boundary that obtains an external model definition and exposes it as a
PyTorch ``nn.Module`` to Feral Vision. The source is distinct from the model's
training task and from the resulting Model Version.

_Avoid_: Model architecture, Artifact

### Model Lifecycle Management

The practice of registering, evaluating, promoting, and retiring Model Versions
while preserving registry provenance, the metadata needed to load and run them,
and experiment-tracked references to the exact DVC Dataset Artifacts used for
training.

_Avoid_: Experiment tracking, model tracking
