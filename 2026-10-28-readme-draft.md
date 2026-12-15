# Feral Vision

Feral Vision contains computer-vision training and inference tools, along with
the recipes and scripts for the Feral Vision project. The reusable Python
library is named `sightkit-learn`; its import name is `sightkit_learn`.
See the [package metadata](pyproject.toml) and [project layout](docs/domain/modules.md).

The project's stated research aim is feral-cat instance segmentation from
mobile images, with tracking, population monitoring, and trap-neuter-return as
downstream uses. This is a research aim, not a claim of measured field accuracy.
See the [existing project description](https://github.com/matthewdmanning/feral-vision/blob/cabd21c7ff1465ca2a4a47d4e82d5c3e3dbd5d8a/README.md#L3-L5).

[TODO: Maintainer to confirm the intended user groups.]

## Start here

- [Quickstart](docs/guide/quickstart.rst)
- [Dataset guide](docs/guide/dataset.rst)
- [Training guide](docs/guide/training.rst)
- [Inference guide](docs/guide/inference.rst)
- [User guide and API reference](docs/index.rst)

## What the tools include

| Area | What is in the repository |
| --- | --- |
| Model setup | Tools to list providers, find models, inspect their metadata, and save or retrieve local model definitions. See the [model inspector guide](docs/guide/quickstart.rst#model-inspector). |
| Dataset registration | A [registration script](feral-vision/scripts/data/register.sh) that checks for `images/` and `annotations/`, then calls `dvc add` and `dvc push` for one prepared Dataset. |
| Training | A [PyTorch training loop](src/sightkit_learn/training/trainer.py) with configurable models, losses, optimizers, and checkpoint selection. |
| Inference | A [predictor](src/sightkit_learn/inference/predictor.py) that loads a model through MLflow and runs prepared inputs. Without a postprocessor, it returns the model's native outputs. |
| Experiment tracking | [MLflow integration](src/sightkit_learn/training/tracking.py) for resolved configuration, epoch metrics, and model publication. |

### What the tests cover

The table describes the current test code. Mocked model retrieval is identified
separately from actual local model execution; these checks are not pretrained
model accuracy benchmarks.

| Test case | Actual execution | What is mocked |
| --- | --- | --- |
| Paired images and masks | Local PNG data, a small convolutional model, training, and prediction | MLflow model retrieval |
| Image classification | TorchVision `ImageFolder`, a small classifier, and MLflow accuracy evaluation on generated images | MLflow model retrieval |
| Semantic model save/load | A local TorchVision FCN model published to and loaded from MLflow using `pickle` and `pt2` | No provider model download is used |
| COCO boxes and masks | TorchVision Dataset loading and collation | Prediction model |
| Provider task contracts | Configuration and loss-call contracts for TorchVision, Hugging Face, and Ultralytics | Provider models |

Sources: [Dataset/inference tests](tests/test_inference_datasets.py),
[model round-trip tests](tests/test_inference.py), and
[training configuration tests](tests/test_training_configuration.py).

## Deployment environment

The project runs its training workload inside a Linux Docker container. The
[training Dockerfile](feral-vision/deploy/Dockerfile.gcp) defines an Ubuntu 24.04
image with Python 3.12 and CUDA 13, installs the locked runtime dependencies,
and starts the container training script. See the
[training guide](docs/guide/training.rst) for the deployment workflow.

The commands below set up a local environment for library development and
testing. Your workstation can use a different operating system and Python
environment from the container. Results from that local environment need to be
reported separately from checks run inside the deployment container.

## Local development setup

The [package metadata](pyproject.toml) declares Python `>=3.12,<3.14`.
This is the declared version range, not a claim that every environment in that
range has been tested.

Install from this repository. On October 28, 2026, the
[GitHub releases list](https://github.com/matthewdmanning/feral-vision/releases)
was empty and the PyPI project lookup for `sightkit-learn` returned HTTP 404.

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The official uv installer for Linux and macOS is:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then clone the repository and install its locked dependencies, including the
development tools. Run these commands in a new terminal where `uv` is available:

```bash
git clone https://github.com/matthewdmanning/feral-vision.git
cd feral-vision
uv sync --locked --python 3.12 --group dev
```

`--locked` makes uv reject a stale lockfile instead of updating it. Installation
can download Python and dependencies. See the [uv sync documentation](https://docs.astral.sh/uv/concepts/projects/sync/).

The [Linux/Python 3.12 quality job](https://github.com/matthewdmanning/feral-vision/actions/runs/40695013971/job/122840103220)
at commit `cabd21c` successfully installed development dependencies with
`uv sync --group dev` and ran its test step. The locked command above was also
checked locally with `--dry-run`; this was not a fresh installation.

The [detection training settings](feral-vision/conf/train/binary_detection.yaml)
select `device: cuda`.

The local CPU smoke check below passed on Windows 11 with Python 3.12.13 and
PyTorch `2.12.1+cpu`. That result applies to the development environment used for
the check. Container validation is a separate step.

Dataset registration additionally needs Bash, `realpath`, Git, DVC, and a
configured DVC remote with upload access. See the [Dataset prerequisites](docs/guide/dataset.rst).

Docker, GPU access, and cloud setup are covered by the
[training guide](docs/guide/training.rst). A local `uv sync` installs the
development environment; the deployment Dockerfile installs the container's
runtime environment.

## Local smoke check

For a quick check of the local library installation, run this CPU example from
the repository root:

```bash
uv run --no-sync python -c "import torch; from sightkit_learn.models.default import Net; torch.manual_seed(0); model = Net().eval(); outputs = model(torch.zeros(2, 3, 32, 32)); assert tuple(outputs.shape) == (2, 10); print('Output shape:', tuple(outputs.shape))"
```

Expected output:

```text
Output shape: (2, 10)
```

This uses the repository's [small test model](src/sightkit_learn/models/default.py)
at commit `cabd21c`, with randomly initialized weights and seed `0`. Its input is
two generated, all-zero RGB tensors, each 32 by 32 pixels. It does not use a
downloaded Dataset, pretrained weights, credentials, or a GPU. It prints the
result and does not save a checkpoint or create an MLflow run.

The assertion checks that the model returns ten outputs for each input. It does
not test animal recognition or the complete training workflow. The command was
run successfully in the existing environment described above, not a fresh
checkout.

[TODO: Add a verified end-to-end example using a small, shareable Dataset.
Record its license and version, exact starting weights, commands, output paths,
and a result check. Verify the project training example inside its Docker
container, including setup from a fresh checkout.]

## Configuration and repeatability

The [detection Run Recipe](feral-vision/conf/runs/detection.yaml) selects separate
data, model, training, inference, tracking, and augmentation settings. The
repository also contains a [dependency lockfile](uv.lock).

During training with an active MLflow run, the
[tracking code](src/sightkit_learn/training/tracking.py) records the resolved
configuration as `run_config/resolved_config.json`. It records a Dataset
Artifact manifest and its SHA-256 hash when the manifest exists.

For each experiment, retain the following alongside the MLflow run ID and
artifact URI:

- The Git commit, any uncommitted changes, `pyproject.toml`, and `uv.lock`.
- The resolved Run Recipe and the Python, package, and hardware versions used.
- The Dataset's DVC metadata and retained provenance manifest.
- The model definition, starting-weight source, and exact weight-file hash.
- The seed settings and any data ordering or split decisions.

This is a recordkeeping checklist. The current
[tracking code](src/sightkit_learn/training/tracking.py) does not add explicit
Git-revision, dependency-snapshot, or starting-weight-hash records.

Seed handling depends on the entrypoint. The
[augmentation code](src/sightkit_learn/data/augmentations.py) seeds preview
pipelines and uses `seed + image_index` when materializing detection variants.
Its `run_augment_stage` path constructs a pipeline without supplying that seed.
The [trainer](src/sightkit_learn/training/trainer.py) does not set global Python,
NumPy, or PyTorch training seeds. These settings do not establish identical
results across repeated runs or different hardware.

## Data, outputs, and external services

| Item | Location or behavior in the current code |
| --- | --- |
| Saved model definitions | The [model inspector guide](docs/guide/quickstart.rst#model-inspector) specifies `models/registry/model_registry.json`. |
| Best checkpoint | The [trainer](src/sightkit_learn/training/trainer.py) defaults to `models/registry/best.pt`; configuration can select another path. |
| Tracking database | The [Feral Vision tracking settings](feral-vision/conf/tracking/mlflow.yaml) select `sqlite:///mlflow.db`. |
| Predictions | The [predictor](src/sightkit_learn/inference/predictor.py) returns prediction objects to its caller. |
| Dataset upload | The [registration script](feral-vision/scripts/data/register.sh) pushes to the configured DVC remote. |

Relative output paths resolve from the process's working directory. During
deployment, these are paths inside the container. When running locally, they
refer to the local environment. The checkpoint and tracking settings above are
not absolute paths.

The smoke check above has no output files or MLflow artifacts. For training,
the configured tracking URI and MLflow artifact location determine where run
records and model files go; the checkpoint path alone does not describe all
outputs. The [local MLflow tests](tests/test_inference.py) explicitly select a
SQLite database and an artifact directory for each test.

The [model inspector](docs/guide/quickstart.rst#model-inspector) uses provider
metadata during discovery and inspection; its offline `get_model` operation
reads a saved definition without contacting a provider or MLflow. Dataset
registration uploads through the configured DVC remote. Inference loads the
selected MLflow model URI, so it can require remote access depending on that URI.
See the [Dataset guide](docs/guide/dataset.rst) and
[inference guide](docs/guide/inference.rst) for setup details.

## Repository layout

The [module guide](docs/domain/modules.md) defines these parts:

| Path | Purpose |
| --- | --- |
| `src/sightkit_learn/` | Reusable Python library. |
| `src/templates/` | Starter files to copy and customize. |
| `feral-vision/` | Recipes, scripts, and resources for the Feral Vision project. |
| `tools/`, `tests/`, `docs/` | Development tools, tests, and documentation. |

The [build configuration](pyproject.toml) selects `sightkit_learn` and
`templates` as its package modules.

## Status and limitations

Local Dataset registration is implemented. The
[Dataset guide](docs/guide/dataset.rst) records that the cloud publisher still
bypasses that registration step and does not automatically link its retained
manifest to an exact DVC version. Training logs a manifest when one is present;
this does not fill that missing connection.

The [module guide](docs/domain/modules.md) places deployment and promotion of
trained models outside the project scope. The Docker deployment described here
provides the environment for training.

Validation checked on October 28, 2026:

| Check | Result and limit |
| --- | --- |
| [Linux/Python 3.12 quality job at `cabd21c`](https://github.com/matthewdmanning/feral-vision/actions/runs/40695013971/job/122840103220) | Installation and test steps succeeded. The workflow excludes tests marked `gpu` or `slow`. |
| Locked sync with `--dry-run` on the existing Windows environment | Resolved dependencies and reported that it would make no changes. No fresh installation was performed. |
| CPU smoke command above | Passed; output shape `(2, 10)`. |
| Inference tests in the Windows development environment | Stopped while loading `tests/conftest.py`: a TorchVision import reached `getpass.getuser()` and failed with `ModuleNotFoundError: No module named 'pwd'`. No test cases ran. This was a host-environment failure; the deployment container was not tested. |

The [CI configuration](.github/workflows/quality.yml) runs quality checks on
`ubuntu-latest`, with Python 3.12 as its default. A separate
[manual workflow](.github/workflows/prod.yml) also configures Python 3.13; that
configuration alone is not a passing test result. These CI and workstation
checks do not validate the Docker deployment or establish animal-detection
accuracy, field performance, or GPU throughput.

## Development and support

From the repository root, install development dependencies and run the same
test selection used by the quality workflow:

```bash
uv sync --locked --python 3.12 --group dev
uv run python -m pytest -m "not gpu and not slow" -q --tb=short
```

The Linux CI result and local Windows collection failure are recorded above.
These are development checks, separate from the usage smoke check.

- [Coding standards](docs/agents/coding-standards.md)
- [Testing instructions](docs/agents/testing.md)
- [Architecture and module layout](docs/domain/modules.md)

Use [GitHub Issues](https://github.com/matthewdmanning/feral-vision/issues) to
report bugs or request features. The repository has
[bug, feature, and task templates](.github/ISSUE_TEMPLATE).
Read the coding and testing instructions before contributing, and describe
what you changed and how you checked it.

[TODO: Maintainer to choose a channel for general usage questions. GitHub
Discussions is disabled, and the issue configuration still contains placeholder
contact URLs.]

## License and citation

No project license file or citation file was found in the repository, and the
[GitHub repository metadata](https://api.github.com/repos/matthewdmanning/feral-vision)
reported no license on October 28, 2026. Dataset and pretrained-weight terms must
be checked with their respective sources.

[TODO: Maintainer to specify the code license and preferred citation.]
