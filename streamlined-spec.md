# Specification: Reproducible Computer Vision Training Architecture

Status: work in progress. Sections marked **Proposed** are not yet confirmed.

## Purpose

Replace DVC. Intermediate data is rebuilt on demand, not versioned. A run is
identified by its inputs and parameters.

## Vocabulary

Terms follow MLflow where MLflow defines them. `docs/domain/glossary.md` holds
the full definitions.

| Term | Meaning |
| --- | --- |
| Experiment | A named group of runs that share a research question. |
| Run | One training of one model, from start to finish, with one resolved Hydra config, one Dataset Variant and fixed seeds. |
| Run metadata | Info fields that describe a run: MLflow's `runs`, `params`, `tags`, `datasets` and `inputs` tables. |
| Metrics | Results in MLflow's `metrics` table. Each value has a `step`; the step is the epoch. |
| Artifact | MLflow's term: an output file of a run, such as weights. Artifacts are not in the database. |
| Database entry | A record in the tracking database. |
| Registered Model | An architecture, without weights. |
| Model Version | The weights at one step of one run. |
| Original data source | The persistent, unmodified data that every Dataset Variant starts from. |
| Modification | A change to data set in the Hydra config, such as conversion or augmentation. |
| Dataset Variant | An original data source plus any modifications, with all their parameters and seeds. |

## Invariants

### Saved operations

- Use a package, in Python or another language, for any function that has a CLI
  pathway. Scripts can be saved to version control; CLI commands cannot.
- Python client libraries replace `gcloud` completely.
- Bash is allowed only inside a committed script.
- Agents may run ad hoc commands during development. This rule covers committed
  content only.

### Rebuilt intermediate data

Intermediate data is rebuilt on demand on the compute instance's scratch storage.
It is never versioned or cached.

### No repeated runs

- Never execute a run whose parameters and inputs match an earlier run.
- Before compute starts, preflight looks for a FINISHED run with the same
  fingerprint. On a match, it returns that run and starts no compute.
- Exception: a run that matches an earlier run except for a higher number of
  epochs is allowed. Preflight asks the user to confirm it first.

### Reconstructibility

Any run can be rebuilt from `<project_git_commit>`, `<framework_git_commit>`, the
original data source, and the resolved Hydra config.

## Repositories

### Source state in Git

Git holds only configs, infrastructure definitions and scripts. It holds no
datasets, databases or artifacts. A file that cannot be diffed does not go in
Git.

### Framework repository (`<framework_repo>`)

- A reusable computer vision training framework, not tied to one project.
- It holds the training engine, Hydra configuration helpers, base schemas,
  fingerprinting, MLflow tracking, code that reads and modifies data, and all
  adapters: Model Source Adapters and Data Source Adapters.
- It holds no images, except images that are part of its test suite.
- It never imports `<project_repo>`. Other ML types are out of scope.

### Project repository (`<project_repo>`, this repository)

Feral Vision's configuration trees, project-specific data transformations and
model implementations, project validation schemas, and Terraform definitions.

### Dependency flow (`<project_repo>` → `<framework_repo>`)

- `<framework_repo>` defines interfaces, registries and base schemas.
- `<project_repo>` passes its concrete implementations to them through Python calls.
- During parallel development, `<project_repo>` installs `<framework_repo>` as an
  editable dependency from a sibling clone. At stable milestones it pins an exact
  commit.

## Resources

Terraform in `<project_repo>` provisions, updates and tears down every cloud
resource. An operator runs Terraform by hand. Terraform never runs in CI.

| Resource | Contents |
| --- | --- |
| Original data source | Immutable data in object storage. |
| Tracking store | One object in a versioned bucket: MLflow's default SQLite database. |
| Artifact store | Object storage for MLflow artifacts. |
| Compute instance | Temporary. Its scratch storage holds intermediate data and is wiped after each run. |
| Container image | Dependencies only. It is rebuilt only when `uv.lock` changes. |

### Tracking store access

- A run downloads only the database object, not the whole bucket.
- MLflow writes database entries to the local copy. The container code uploads
  the database at each checkpoint, as a new object version.
- Access requires authentication.
- A crash loses at most the metrics since the last checkpoint. That cost is
  accepted.

### Code on the compute instance

At startup, the compute instance fetches both repositories at the run's two
commits. A deploy key in the secret store grants access. Both commits must be
pushed before the run starts.

## Configuration

- Compose configs with the Hydra Compose API only.
- The resolved Hydra config is the run's parameters.
- Keep the current Hydra structured configs: dataclasses registered in Hydra's
  ConfigStore. Each YAML file merges onto a typed node, which checks types and
  rejects unknown keys. Each variant, such as an optimizer, has its own schema in
  a config group.
- Log the resolved Hydra config as flattened MLflow `params`, so it is in the
  database. Today it is logged only as an artifact.
- `store_weights` is a config option outside the fingerprint. Storing weights is
  rare.

## Dataset Variant identity

Each run logs its Dataset Variant with `mlflow.log_input` as a `MetaDataset`:

| MLflow field | Value |
| --- | --- |
| `digest` | A hash of two inputs: (1) the original data checksum, and (2) the modification config, including parameters and seeds. |
| `source` | The original data source URI. |

- The modification config is part of the resolved Hydra config, which is logged
  as `params`.
- `MetaDataset` does not hash data. Code must always pass the digest.
- MLflow's `digest` column is `VARCHAR(36)`. MLflow's own digests are 8-character
  MD5 prefixes.
- **Proposed:** compute the digest with BLAKE2b at a 16-byte digest size. It gives
  32 hex characters natively, with no truncation.
- **Proposed:** compute the original data checksum from the content hashes that
  the object store reports, without downloading the data.

## Run identity

- **Repository state:** read the HEAD commit of both repositories. Verify clean
  working trees per the execution policy.
- **Fingerprint:** a hash of three inputs:
  1. The original data checksum.
  2. The content hash of every Python source file in both repositories, found
     through `module.__file__`, so editable changes count.
  3. The resolved Hydra config.
- **Proposed:** add the `uv.lock` content hash to the fingerprint.
- Hardware info and `store_weights` are not part of the fingerprint.

## Tracking

- Preflight dedup queries FINISHED runs with `tags.fingerprint == <fingerprint>`.
- Each run records:
  - **Tags:** the fingerprint, both commits, hardware info and `model_family`.
  - **Params:** the resolved Hydra config.
  - **Datasets:** the Dataset Variant digest and source.
  - **Metrics:** by step.
  - **Artifacts:** weights, only when `store_weights` is set.

## Proposed, not yet confirmed

1. Execution policy: dirty working trees may run, but never log or dedup.
2. Configs pin external model weights by revision or checksum.
3. Configs may cite `runs:/<id>` URIs as inputs.
4. Preflight drops its manifest checks. It moves its config and model fit checks
   into schema validation.
5. Remove the Parameter Manager run settings.

## Tracked issues

- #153: document deterministic training in the framework docs.
- To create: extend the Hydra config with a tracking section covering the metrics
  to record, `store_weights` and experiment info. It must stay compatible with
  MLflow.
